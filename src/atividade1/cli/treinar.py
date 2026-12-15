"""Treina o modelo base (BasicModel) com o loop do cap. 5 do livro e as melhorias do Apêndice D.

O learning rate segue o Apêndice D: warmup linear nos primeiros 20% dos passos (de 3e-5 até `--lr`)
e depois cosine decay até 1e-6, com gradient clipping (norma 1,0) a partir do fim do warmup.
`--agenda constante --max-norma-grad 0` volta ao loop do cap. 5 (lr fixo, sem clipping).

Por padrão usa as quatro otimizações de `ch05/10_llm-training-speed`: atenção com
`scaled_dot_product_attention` (QKV unificado), precisão mista fp16 com GradScaler, AdamW fused e
`torch.compile`. `--vanilla` desliga todas (o treino original do livro); cada uma também pode ser
ligada ou desligada sozinha.

`--feed-forward` troca o FFN denso por um MoE (treinos 2 e 3 da pós):
`moe-ativos` tem os mesmos parâmetros ativos por token que o denso e `moe-totais` os mesmos
parâmetros totais.

`--posicao rope` troca o embedding posicional aprendido pelo RoPE (treino 4 da pós); a extrapolação
para janelas maiores é medida depois com `atividade1-avaliar-contexto`.

`--emb-dim`, `--camadas` e `--cabecas` mudam o tamanho do modelo (padrão: a configuração base,
256 / 4 / 4). Treinos com outro tamanho não são comparáveis com os da atividade.
"""

import argparse
import os

import torch

from .. import agenda, config
from ..agenda import AgendaLR
from ..corpus import conferir_corpus, localizar_corpus
from ..data import criar_dataloader, lotes_da_epoca, pre_tokenizar
from ..models import (ATENCOES, FEED_FORWARDS, BasicModel, contar_parametros,
                      POSICOES, contar_parametros_ativos, detectar_atencao, detectar_feed_forward,
                      detectar_posicao)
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


def argumentos_moe(args):
    """Argumentos do MoE, ou None para o FFN denso."""
    if args.feed_forward == "denso":
        return None
    return {"num_experts": args.especialistas, "top_k": args.top_k,
            "fator_capacidade": args.fator_capacidade}


def config_do_treino(args):
    """GPT_CONFIG com o tamanho escolhido (`--emb-dim`, `--camadas`, `--cabecas`)."""
    if args.emb_dim % args.cabecas:
        raise SystemExit(f"--emb-dim {args.emb_dim} não é múltiplo de --cabecas {args.cabecas}")
    if args.posicao == "rope" and (args.emb_dim // args.cabecas) % 2:
        raise SystemExit("Com RoPE, a dimensão de cada cabeça (emb_dim / cabeças) tem de ser par")
    return {**config.GPT_CONFIG, "emb_dim": args.emb_dim, "n_layers": args.camadas,
            "n_heads": args.cabecas}


def herdar_otimizacoes(args, caminho_checkpoint):
    """Na retomada, a arquitetura e a precisão têm que ser as do treino original.

    A atenção e o FFN mudam os pesos, e a precisão muda o GradScaler. Por isso eles vêm do
    checkpoint (treinos antigos, sem esse registro, eram ingênua + fp32 + denso). AdamW fused e
    compile podem mudar entre execuções: valem os argumentos desta.
    """
    ck = torch.load(caminho_checkpoint, map_location="cpu", weights_only=False)
    salvos = ck.get("extra", {}).get("metadados", {})
    atencao = salvos.get("atencao", detectar_atencao(ck["model"]))
    precisao = salvos.get("precisao", "fp32")
    feed_forward = salvos.get("feed_forward", "denso")
    posicao = salvos.get("posicao", detectar_posicao(ck["model"]))
    if (atencao, precisao, feed_forward, posicao) != (args.atencao, args.precisao,
                                                      args.feed_forward, args.posicao):
        print(f"Retomada: usando atencao={atencao}, precisao={precisao}, "
              f"feed_forward={feed_forward} e posicao={posicao}, como no treino original")
    args.atencao, args.precisao, args.feed_forward = atencao, precisao, feed_forward
    args.posicao = posicao
    # O tamanho também é o do treino original (checkpoints antigos não registravam: o padrão)
    cfg_salvo = {**config.GPT_CONFIG, **salvos.get("config", {})}
    tamanho = (cfg_salvo["emb_dim"], cfg_salvo["n_layers"], cfg_salvo["n_heads"])
    if tamanho != (args.emb_dim, args.camadas, args.cabecas):
        print(f"Retomada: usando emb_dim {tamanho[0]}, {tamanho[1]} camadas e {tamanho[2]} "
              "cabeças, como no treino original")
    args.emb_dim, args.camadas, args.cabecas = tamanho
    if salvos.get("moe"):
        args.especialistas = salvos["moe"]["num_experts"]
        args.top_k = salvos["moe"]["top_k"]
        args.fator_capacidade = salvos["moe"]["fator_capacidade"]
    if "coef_balanceamento" in salvos:
        args.coef_balanceamento = salvos["coef_balanceamento"]
    # O cronograma do lr e o clipping são os do treino original (os treinos de antes do
    # Apêndice D, sem esse registro, usavam lr constante e nenhum clipping)
    args.agenda_salva = salvos.get("agenda_lr")
    args.agenda = "cosseno" if args.agenda_salva else "constante"
    if args.agenda_salva:  # para o historico.json registrar a curva usada, não os padrões
        args.lr = args.agenda_salva["lr_pico"]
        args.lr_inicial = args.agenda_salva["lr_inicial"]
        args.lr_minimo = args.agenda_salva["lr_minimo"]
        args.fracao_warmup = args.agenda_salva["fracao_warmup"]
    args.max_norma_grad = salvos.get("max_norma_grad") or 0


def criar_agenda(args, passos_por_epoca):
    """AgendaLR do Apêndice D (ou None, com `--agenda constante`).

    A curva cobre o treino inteiro: `--epochs` épocas, ou `--max-steps` passos se for menor.
    Na retomada, vale a curva salva no checkpoint.
    """
    if args.agenda == "constante":
        return None
    if getattr(args, "agenda_salva", None):
        return AgendaLR(**args.agenda_salva)
    total = passos_por_epoca * args.epochs
    if args.max_steps is not None:
        total = min(total, args.max_steps)
    return AgendaLR(total_passos=total, lr_pico=args.lr, lr_inicial=args.lr_inicial,
                    lr_minimo=args.lr_minimo, fracao_warmup=args.fracao_warmup)


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE,
                        help="learning rate de pico (com --agenda constante, o lr fixo)")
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
                        help="continua um treino: nome (ex.: moe_ativos), pasta ou checkpoint.pt; "
                             "sem valor, o treino mais recente")
    parser.add_argument("--nome", default=None,
                        help="nome da pasta do treino novo em {work-dir}/ (ex.: moe_ativos); "
                             "sem ele, a próxima model-NN")

    tam = parser.add_argument_group("tamanho do modelo (padrão: a configuração base da atividade)")
    tam.add_argument("--emb-dim", type=int, default=config.GPT_CONFIG["emb_dim"],
                     help=f"dimensão do embedding (padrão {config.GPT_CONFIG['emb_dim']})")
    tam.add_argument("--camadas", type=int, default=config.GPT_CONFIG["n_layers"],
                     help=f"blocos transformer (padrão {config.GPT_CONFIG['n_layers']})")
    tam.add_argument("--cabecas", type=int, default=config.GPT_CONFIG["n_heads"],
                     help=f"cabeças de atenção; --emb-dim tem de ser múltiplo "
                          f"(padrão {config.GPT_CONFIG['n_heads']})")

    apd = parser.add_argument_group("loop de treino do Apêndice D (padrão: ligado)")
    apd.add_argument("--agenda", choices=["cosseno", "constante"], default="cosseno",
                     help="cosseno: warmup linear + cosine decay (Apêndice D), com pico em --lr; "
                          "constante: lr fixo em --lr (loop do cap. 5)")
    apd.add_argument("--fracao-warmup", type=float, default=agenda.FRACAO_WARMUP,
                     help="fração dos passos com warmup linear (padrão 0,2, como no livro)")
    apd.add_argument("--lr-inicial", type=float, default=agenda.LR_INICIAL,
                     help="lr no primeiro passo do warmup")
    apd.add_argument("--lr-minimo", type=float, default=agenda.LR_MINIMO,
                     help="lr no fim do cosine decay")
    apd.add_argument("--max-norma-grad", type=float, default=agenda.MAX_NORMA_GRAD,
                     help="gradient clipping depois do warmup (0 desliga)")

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
    arq = parser.add_argument_group("posição dos tokens (treino 4)")
    arq.add_argument("--posicao", choices=POSICOES, default="aprendida",
                     help="aprendida: embedding posicional do livro, somado na entrada; "
                          "rope: gira Q e K em cada camada (posição relativa, roda com janelas "
                          "maiores que a do treino)")
    moe = parser.add_argument_group("mixture of experts (treinos 2 e 3)")
    moe.add_argument("--feed-forward", choices=list(FEED_FORWARDS), default="denso",
                     help="denso: o FFN do livro; moe-ativos: MoE com os mesmos parâmetros ativos "
                          "por token (treino 2); moe-totais: MoE com os mesmos parâmetros totais "
                          "(treino 3)")
    moe.add_argument("--especialistas", type=int, default=config.MOE["num_experts"])
    moe.add_argument("--top-k", type=int, default=config.MOE["top_k"])
    moe.add_argument("--fator-capacidade", type=float, default=config.MOE["fator_capacidade"],
                     help="capacidade de cada especialista no treino, em múltiplos da carga média "
                          "(0 = sem descarte)")
    moe.add_argument("--coef-balanceamento", type=float, default=config.COEF_BALANCEAMENTO,
                     help="peso α da loss de balanceamento (Switch Transformer); 0 desliga")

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

    ctx = config.GPT_CONFIG["context_length"]
    pin = device.type == "cuda"
    train_loader = criar_dataloader(train_ids, args.batch_size, ctx, ctx, shuffle=True,
                                    drop_last=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = criar_dataloader(val_ids, args.batch_size, ctx, ctx, shuffle=False,
                                  drop_last=False, num_workers=args.num_workers, pin_memory=pin)
    print(f"Treino: {len(train_loader):,} lotes por época | Validação: {len(val_loader):,} lotes")

    # Cada treino novo vai para {work-dir}/<nome> (ou a próxima model-NN); --retomar reusa a pasta dele
    if args.retomar and args.nome:
        raise SystemExit("Use --nome só para treinos novos; para continuar um, --retomar NOME.")
    if args.retomar:
        try:
            pasta, caminho_checkpoint = resolver(args.work_dir, args.retomar, "checkpoint.pt")
        except FileNotFoundError as erro:
            raise SystemExit(f"Não dá para retomar: {erro}")
        herdar_otimizacoes(args, caminho_checkpoint)
    else:
        try:
            pasta = nova_execucao(args.work_dir, args.nome)
        except (FileExistsError, ValueError) as erro:
            raise SystemExit(f"Não dá para criar o treino: {erro}")
        caminho_checkpoint = os.path.join(pasta, "checkpoint.pt")
    print(f"Pasta do treino: {pasta}")
    cfg = config_do_treino(args)
    print(f"Tamanho: emb_dim {cfg['emb_dim']}, {cfg['n_layers']} camadas, "
          f"{cfg['n_heads']} cabeças, contexto {cfg['context_length']}")
    caminho_historico = os.path.join(pasta, "historico.json")

    torch.manual_seed(config.SEED)
    
    moe_args = argumentos_moe(args)
    model = BasicModel(cfg, atencao=args.atencao, feed_forward=args.feed_forward, moe=moe_args,
                       posicao=args.posicao)
    model.to(device)
    
    parametros = {"total": contar_parametros(model)[0], "ativos": contar_parametros_ativos(model)}
    print(f"Parâmetros: {parametros['total']:,} no total, {parametros['ativos']:,} ativos por token")
    
    if moe_args:
        print(f"MoE ({args.feed_forward}): {args.especialistas} especialistas, top-{args.top_k}, "
              f"dimensão oculta {model.trf_blocks[0].ff.dim_oculta}, "
              f"capacidade {args.fator_capacidade}, α = {args.coef_balanceamento}")
    
    optimizer = criar_adamw(model, args, device)
    otimizacoes = {"atencao": args.atencao, "precisao": args.precisao,
                   "adamw_fused": args.adamw_fused, "compile": args.compile}
    
    print("Otimizações:", ", ".join(f"{k}={v}" for k, v in otimizacoes.items()))
    
    print(f"Posição: {'RoPE (gira Q e K)' if args.posicao == 'rope' else 'embedding aprendido'}")
    
    agenda_lr = criar_agenda(args, len(train_loader))
    max_norma_grad = args.max_norma_grad or None
    if agenda_lr is not None:
        print(f"Learning rate (Apêndice D): warmup de {agenda_lr.warmup} passos "
              f"({agenda_lr.lr_inicial:.0e} → {agenda_lr.lr_pico:.0e}), cosine decay até "
              f"{agenda_lr.lr_minimo:.0e} no passo {agenda_lr.total_passos}")
    else:
        print(f"Learning rate constante: {args.lr:.0e}")
    print(f"Gradient clipping: {f'norma {max_norma_grad}' if max_norma_grad else 'desligado'}")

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
                         "pasta": pasta, "otimizacoes": otimizacoes,
                         "feed_forward": args.feed_forward, "moe_config": moe_args,
                         "posicao": args.posicao, "parametros": parametros},
        metadados={"config": cfg, "batch_size": args.batch_size,
                   "atencao": args.atencao, "precisao": args.precisao,
                   "feed_forward": args.feed_forward, "moe": moe_args,
                   "posicao": args.posicao,
                   "coef_balanceamento": args.coef_balanceamento,
                   "agenda_lr": agenda_lr.como_dict() if agenda_lr else None,
                   "max_norma_grad": max_norma_grad},
        precisao=args.precisao,
        compilar=args.compile,
        coef_balanceamento=args.coef_balanceamento,
        agenda_lr=agenda_lr,
        max_norma_grad=max_norma_grad,
    )
    if args.retomar:
        try:
            trainer.load_checkpoint(caminho_checkpoint)
        except ValueError as erro:
            raise SystemExit(str(erro))

    historico = trainer.train(num_epochs=args.epochs, max_steps=args.max_steps)

    caminho_modelo = os.path.join(pasta, "modelo.pt")
    trainer.save_model(caminho_modelo)

    print("Calculando o BPB na validação inteira...", flush=True)
    bpb_final = trainer.avaliar_bpb_final()

    vazao = historico["tokens_por_s_medio"]
    print(f"Treino concluído em {historico['duracao_s']:.0f} s "
          f"({historico['tempo_treino_s']:.0f} s só de passos de treino, somando retomadas)")
    print(f"Vazão média: {vazao:,.0f} tokens/s" if vazao else "Vazão média: -")
    if bpb_final is not None:
        print(f"BPB na validação inteira: {bpb_final:.4f}")
    print(f"Pico de memória: {historico['memoria_pico_gb']:.2f} GB "
          f"({historico['memoria_pico_fonte']})")
    print(f"Modelo salvo em {caminho_modelo}; histórico em {caminho_historico}")


if __name__ == "__main__":
    main()
