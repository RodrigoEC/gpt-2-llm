"""Treina o modelo base (BasicModel) com o loop do cap. 5 do livro (sem otimizações)."""

import json
import os

import torch

from .. import config
from ..corpus import conferir_corpus, localizar_corpus
from ..data import criar_dataloader, lotes_da_epoca, pre_tokenizar
from ..models import BasicModel, contar_parametros
from ..tokenizer import TokenizadorUFCG
from ..training import ModelTrainer
from . import parser_base


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--eval-freq", type=int, default=5)
    parser.add_argument("--eval-iter", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="para depois de N passos (só para testes rápidos)")
    parser.add_argument("--start-context", default="Este trabalho tem como objetivo")
    parser.add_argument("--checkpoint-every", type=int, default=200,
                        help="salva {work-dir}/checkpoint.pt a cada N passos (0 desliga)")
    parser.add_argument("--retomar", nargs="?", const="auto", default=None, metavar="CHECKPOINT",
                        help="continua de um checkpoint (padrão: {work-dir}/checkpoint.pt)")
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

    torch.manual_seed(config.SEED)
    model = BasicModel(cfg)
    model.to(device)
    print(f"Parâmetros: {contar_parametros(model)[0]:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(args.work_dir, exist_ok=True)

    def lotes(epoca, pular):
        return lotes_da_epoca(train_ids, epoca, args.batch_size, ctx, pular=pular,
                              num_workers=args.num_workers, pin_memory=pin)

    trainer = ModelTrainer(
        model, optimizer, train_loader, val_loader, device, tokenizer,
        eval_freq=args.eval_freq, eval_iter=args.eval_iter, start_context=args.start_context,
        lotes_da_epoca=lotes,
        checkpoint_path=os.path.join(args.work_dir, "checkpoint.pt"),
        checkpoint_every=args.checkpoint_every or None,
        metadados={"config": cfg, "batch_size": args.batch_size},
    )
    if args.retomar:
        try:
            trainer.load_checkpoint(None if args.retomar == "auto" else args.retomar)
        except ValueError as erro:
            raise SystemExit(str(erro))

    historico = trainer.train(num_epochs=args.epochs, max_steps=args.max_steps)
    print(f"Treino concluído em {trainer.duracao:.0f} s (total, somando retomadas)")

    caminho_modelo = os.path.join(args.work_dir, "modelo.pt")
    trainer.save_model(caminho_modelo)
    with open(os.path.join(args.work_dir, "historico.json"), "w") as f:
        json.dump({"config": cfg, "args": vars(args), "duracao_s": trainer.duracao, **historico},
                  f, indent=2)
    print(f"Modelo salvo em {caminho_modelo}; histórico em {args.work_dir}/historico.json")


if __name__ == "__main__":
    main()
