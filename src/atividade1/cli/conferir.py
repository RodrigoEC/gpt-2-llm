"""Confere tokenizador, dataset, dataloaders, modelo, checkpoint e BPB antes de treinar."""

import math
import os
import tempfile

import numpy as np
import torch

from .. import config
from ..checkpoint import carregar_checkpoint, salvar_checkpoint
from ..corpus import conferir_corpus, localizar_corpus
from ..data import GPTDatasetTokens, GPTDatasetV1, criar_dataloader, pre_tokenizar
from ..metrics import bits_por_byte, calcular_bytes_por_token
from ..models import BasicModel, contar_parametros, generate_text_simple
from ..tokenizer import TokenizadorUFCG, fertilidade
from ..training import calc_loss_batch
from . import parser_base


def titulo(texto):
    print(f"\n## {texto}")


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    device = config.escolher_dispositivo(args.device)
    print("Dispositivo:", config.descrever_dispositivo(device))

    data_dir = localizar_corpus(args.data_dir)
    conferir_corpus(data_dir)
    print("Corpus:", data_dir, sorted(os.listdir(data_dir)))

    titulo("Tokenizador")
    tokenizer = TokenizadorUFCG.do_corpus(data_dir)
    print("Vocabulário:", tokenizer.n_vocab, "| id de <|endoftext|>:", tokenizer.eot_id)
    exemplo = "Este trabalho tem como objetivo analisá-lo à luz da literatura."
    ids = tokenizer.encode(exemplo)
    print(ids)
    print([tokenizer.decode([i]) for i in ids])
    print(tokenizer.decode(ids))
    with open(os.path.join(data_dir, "val.txt"), encoding="utf-8") as f:
        amostra = f.read(200_000)
    print(f"Fertilidade numa amostra da validação: {fertilidade(tokenizer, amostra):.2f} tokens por palavra")

    titulo("Pré-tokenização")
    train_ids = pre_tokenizar("train", tokenizer, data_dir, args.work_dir)
    val_ids = pre_tokenizar("val", tokenizer, data_dir, args.work_dir)
    print(f"Treino: {len(train_ids):,} tokens | Validação: {len(val_ids):,} tokens")

    titulo("Dataset: GPTDatasetTokens == GPTDatasetV1 do livro")
    trecho = tokenizer.decode(val_ids[:5000])
    ds_livro = GPTDatasetV1(trecho, tokenizer, max_length=64, stride=32)
    ds_nosso = GPTDatasetTokens(np.asarray(tokenizer.encode(trecho), dtype=np.uint16),
                                max_length=64, stride=32)
    assert len(ds_livro) == len(ds_nosso)
    assert all(torch.equal(ds_livro[k][0], ds_nosso[k][0]) and torch.equal(ds_livro[k][1], ds_nosso[k][1])
               for k in range(len(ds_livro)))
    print(f"OK: {len(ds_livro)} janelas idênticas")

    titulo("DataLoaders")
    cfg = config.GPT_CONFIG
    ctx = cfg["context_length"]
    pin = device.type == "cuda"
    train_loader = criar_dataloader(train_ids, args.batch_size, ctx, ctx, shuffle=True,
                                    drop_last=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = criar_dataloader(val_ids, args.batch_size, ctx, ctx, shuffle=False,
                                  drop_last=False, num_workers=args.num_workers, pin_memory=pin)
    tokens_por_lote = args.batch_size * ctx
    print(f"Treino: {len(train_loader):,} lotes por época ({len(train_loader) * tokens_por_lote:,} tokens)")
    print(f"Validação: {len(val_loader):,} lotes")
    x, y = next(iter(train_loader))
    print("Entrada:", x.shape, x.dtype, "| Alvo:", y.shape)
    print("O alvo é a entrada deslocada uma posição:", torch.equal(x[0, 1:], y[0, :-1]))
    print("Início da primeira janela do lote:\n", tokenizer.decode(x[0, :60].tolist()))

    titulo("BasicModel")
    model = BasicModel(cfg).to(device)
    total, sem_cabeca = contar_parametros(model)
    print(f"Parâmetros: {total:,} ({sem_cabeca:,} se a cabeça de saída compartilhasse os pesos do embedding)")
    model.eval()
    with torch.no_grad():
        loss = calc_loss_batch(x, y, model, device)
    print(f"Loss inicial: {loss.item():.2f} (esperado ≈ {math.log(cfg['vocab_size']):.2f})")
    contexto = torch.tensor([tokenizer.encode("A partir de uma pesquisa")], device=device)
    saida = generate_text_simple(model, contexto, max_new_tokens=15, context_size=ctx)
    print("Geração sem treino:", tokenizer.decode(saida[0].tolist()))

    titulo("Checkpoint")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "checkpoint_teste.pt")
        salvar_checkpoint(ckpt, model, optimizer, passo=0, epoca=0, lote_na_epoca=0)
        print("Salvo e recarregado:", carregar_checkpoint(ckpt, model, optimizer, device)[:3])

    titulo("Bits por byte")
    bpt = calcular_bytes_por_token(tokenizer)
    print(f"BPB do modelo não treinado (amostra): "
          f"{bits_por_byte(model, val_loader, bpt, device, max_lotes=5):.2f}")


if __name__ == "__main__":
    main()
