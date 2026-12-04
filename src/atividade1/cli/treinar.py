"""Treina o modelo base (BasicModel) com o loop do cap. 5 do livro.

Por padrão usa as quatro otimizações de `ch05/10_llm-training-speed`: atenção com
`scaled_dot_product_attention` (QKV unificado), precisão mista fp16 com GradScaler, AdamW fused e
`torch.compile`. `--vanilla` desliga todas (o treino original do livro); cada uma também pode ser
ligada ou desligada sozinha.
"""

import argparse
import os

import torch

from .. import config
from ..corpus import conferir_corpus, localizar_corpus
from ..data import criar_dataloader, lotes_da_epoca, pre_tokenizar
from ..models import ATENCOES, BasicModel, contar_parametros, detectar_atencao
from ..runs import nova_execucao, resolver
from ..tokenizer import TokenizadorUFCG
from ..training import ModelTrainer
from . import parser_base


def criar_adamw(model, args, device):
    """AdamW do livro; com `--adamw-fused`, a versão fused (se o dispositivo suportar)."""
    kwargs = {"lr": args.lr, "weight_decay": args.weight_decay}
    if args.adamw_fused:
        try:
            return torch.optim.AdamW(model.parameters(), fused=True, **kwargs)
        except (RuntimeError, ValueError) as erro:
            print(f"Aviso: AdamW fused indisponível em {device.type} ({erro}); usando o comum.")
            args.adamw_fused = False
    return torch.optim.AdamW(model.parameters(), **kwargs)


def herdar_otimizacoes(args, caminho_checkpoint):
    """Na retomada, a atenção e a precisão têm que ser as do treino original.

    A atenção muda os nomes dos pesos, e a precisão muda o GradScaler. Por isso elas vêm do
    checkpoint (treinos antigos, sem esse registro, eram ingênua + fp32). AdamW fused e compile
    podem mudar entre execuções: valem os argumentos desta.
    """
    ck = torch.load(caminho_checkpoint, map_location="cpu", weights_only=False)
    salvos = ck.get("extra", {}).get("metadados", {})
    atencao = salvos.get("atencao", detectar_atencao(ck["model"]))
    precisao = salvos.get("precisao", "fp32")
    if (atencao, precisao) != (args.atencao, args.precisao):
        print(f"Retomada: usando atencao={atencao} e precisao={precisao}, como no treino original")
    args.atencao, args.precisao = atencao, precisao


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--eval-freq", type=int, default=167,
                        help="avalia a cada N passos (padrão 167: ~10%% da época de 1.675 passos)")
    parser.add_argument("--eval-iter", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="para depois de N passos (só para testes rápidos)")
    parser.add_argument("--start-context", default="Este trabalho tem como objetivo")
    parser.add_argument("--checkpoint-every", type=int, default=200,
                        help="salva checkpoint.pt na pasta do treino a cada N passos (0 desliga)")
    parser.add_argument("--retomar", nargs="?", const="auto", default=None, metavar="TREINO",
                        help="continua um treino: nome (ex.: model-01), pasta ou checkpoint.pt; "
                             "sem valor, o treino mais recente")

    otim = parser.add_argument_group("otimizações (padrão: todas ligadas)")
    otim.add_argument("--atencao", choices=sorted(ATENCOES), default="flash",
                      help="flash: QKV unificado + scaled_dot_product_attention; "
                           "ingenua: a MultiHeadAttention do livro")
    otim.add_argument("--precisao", choices=["fp32", "fp16", "bf16"], default="fp16",
                      help="fp16: autocast + GradScaler (a T4 não tem bf16); fp32: sem precisão mista")
    otim.add_argument("--adamw-fused", action=argparse.BooleanOptionalAction, default=True,
                      help="AdamW fused (um kernel para todos os parâmetros)")
    otim.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                      help="torch.compile no modelo")
    otim.add_argument("--vanilla", action="store_true",
                      help="parte de todas desligadas (atenção ingênua, fp32, AdamW comum, sem "
                           "compile); as flags acima ainda ligam uma de cada vez, ex.: "
                           "--vanilla --atencao flash")
    # --vanilla só muda os padrões, para que as flags explícitas continuem valendo
    if parser.parse_known_args()[0].vanilla:
        parser.set_defaults(atencao="ingenua", precisao="fp32", adamw_fused=False, compile=False)
    args = parser.parse_args()

    device = config.escolher_dispositivo(args.device)
    print("Dispositivo:", config.descrever_dispositivo(device))

    data_dir = localizar_corpus(args.data_dir)
    conferir_corpus(data_dir)
    tokenizer = TokenizadorUFCG.do_corpus(data_dir)
    train_ids = pre_tokenizar("train", tokenizer, data_dir, args.work_dir)
    val_ids = pre_tokenizar("val", tokenizer, data_dir, args.work_dir)

    cfg = config.GPT_CONFIG
    ctx = cfg["context_length"]
    pin = device.type == "cuda"
    train_loader = criar_dataloader(train_ids, args.batch_size, ctx, ctx, shuffle=True,
                                    drop_last=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = criar_dataloader(val_ids, args.batch_size, ctx, ctx, shuffle=False,
                                  drop_last=False, num_workers=args.num_workers, pin_memory=pin)
    print(f"Treino: {len(train_loader):,} lotes por época | Validação: {len(val_loader):,} lotes")

    # Cada treino novo vai para a próxima pasta {work-dir}/model-NN; --retomar reusa a pasta dele
    if args.retomar:
        try:
            pasta, caminho_checkpoint = resolver(args.work_dir, args.retomar, "checkpoint.pt")
        except FileNotFoundError as erro:
            raise SystemExit(f"Não dá para retomar: {erro}")
        herdar_otimizacoes(args, caminho_checkpoint)
    else:
        pasta = nova_execucao(args.work_dir)
        caminho_checkpoint = os.path.join(pasta, "checkpoint.pt")
    print(f"Pasta do treino: {pasta}")
    caminho_historico = os.path.join(pasta, "historico.json")

    torch.manual_seed(config.SEED)
    model = BasicModel(cfg, atencao=args.atencao)
    model.to(device)
    print(f"Parâmetros: {contar_parametros(model)[0]:,}")
    optimizer = criar_adamw(model, args, device)
    otimizacoes = {"atencao": args.atencao, "precisao": args.precisao,
                   "adamw_fused": args.adamw_fused, "compile": args.compile}
    print("Otimizações:", ", ".join(f"{k}={v}" for k, v in otimizacoes.items()))


    def lotes(epoca, pular):
        return lotes_da_epoca(train_ids, epoca, args.batch_size, ctx, pular=pular,
                              num_workers=args.num_workers, pin_memory=pin)

    trainer = ModelTrainer(
        model, optimizer, train_loader, val_loader, device, tokenizer,
        eval_freq=args.eval_freq, eval_iter=args.eval_iter, start_context=args.start_context,
        lotes_da_epoca=lotes,
        checkpoint_path=caminho_checkpoint,
        checkpoint_every=args.checkpoint_every or None,
        historico_path=caminho_historico,
        historico_extra={"config": cfg, "args": vars(args), "dispositivo": str(device),
                         "pasta": pasta, "otimizacoes": otimizacoes},
        metadados={"config": cfg, "batch_size": args.batch_size,
                   "atencao": args.atencao, "precisao": args.precisao},
        precisao=args.precisao,
        compilar=args.compile,
    )
    if args.retomar:
        try:
            trainer.load_checkpoint(caminho_checkpoint)
        except ValueError as erro:
            raise SystemExit(str(erro))

    historico = trainer.train(num_epochs=args.epochs, max_steps=args.max_steps)

    caminho_modelo = os.path.join(pasta, "modelo.pt")
    trainer.save_model(caminho_modelo)

    vazao = historico["tokens_por_s_medio"]
    print(f"Treino concluído em {historico['duracao_s']:.0f} s "
          f"({historico['tempo_treino_s']:.0f} s só de passos de treino, somando retomadas)")
    print(f"Vazão média: {vazao:,.0f} tokens/s" if vazao else "Vazão média: -")
    print(f"Pico de memória: {historico['memoria_pico_gb']:.2f} GB "
          f"({historico['memoria_pico_fonte']})")
    print(f"Modelo salvo em {caminho_modelo}; histórico em {caminho_historico}")


if __name__ == "__main__":
    main()
