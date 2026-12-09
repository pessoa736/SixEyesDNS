# Demonstração: página estática, Gradio e replay

A demonstração é um extra da entrega: a avaliação do trabalho é feita pelo texto
e pelas métricas, no [README](../README.md). A interface existe para mostrar o
modelo funcionando, na sala ou no navegador.

## Página estática no GitHub Pages

<https://pessoa736.github.io/SixEyesDNS/> roda o CharAE v2 e o v3 no navegador,
sem servidor: `python -m source.export_web` grava os pesos em `web/models/*.json`
e `web/sixeyes.js` refaz a normalização, a tokenização e o forward em JavaScript
puro. `tests/test_web_parity.py` roda o JavaScript no Node e exige o mesmo score
do PyTorch, com diferença menor que 1e-4, e o mesmo parser de log do
`source/process_raw.py`.

- **Testar domínio:** v2 e v3 lado a lado, com o erro por caractere.
- **Monitor ao vivo:** `web/monitor.js` simula um dnsmasq com três cenários
  reproduzíveis, todos com semente fixa: exfiltração em base32, túnel lento com
  nomes curtos e só tráfego normal. Cada linha passa pelo mesmo leitor de log e
  pelo modelo; a regra abre um alerta quando N subdomínios suspeitos diferentes da
  mesma zona aparecem numa janela de T segundos, 5 em 60 s por padrão. O alerta
  aparece como aviso na tela, opcionalmente como notificação do sistema e som, e
  entra na fila do suporte, onde pode ser assumido, resolvido ou marcado como falso
  positivo e baixado como relatório. No Chrome e no Edge, **Acompanhar arquivo de
  log** relê a cada segundo o arquivo de um resolvedor real, como um `tail -f`, por
  exemplo `dnsmasq --log-queries --log-facility=/tmp/dnsmasq.log`.
  `tests/test_web_monitor.py` confere que os cenários se repetem, que a regra conta
  nomes distintos dentro da janela e que o v3 publicado só alerta no túnel. A regra
  de agregação não foi avaliada com dados rotulados.
- **Analisar arquivo:** um `.log` ou `.txt` do dnsmasq, BIND9 ou Unbound, lido no
  navegador, agrupado por domínio e por zona e ordenado pelo score; há um log de
  exemplo com uma rajada de payloads base32.

Publicar: `./scripts/demo/publish-pages.sh` faz `git subtree split` de `web/` e
empurra para a branch `gh-pages`, que é a origem do Pages. O script substitui um
workflow do GitHub Actions porque o token usado não tem o escopo `workflow`.

## Gradio local

```bash
./scripts/demo/gradio.sh
# http://127.0.0.1:7860
```

A interface oferece duas operações:

- **Testar modelo:** escolher HybridAE, CharAE ou DenseAE, informar um domínio e
  ver score, limiar P99, mapa de erro por caractere e erros por atributo.
- **Fine-tuning com log normal:** adaptar uma cópia do checkpoint com um log do
  dnsmasq, BIND9 ou Unbound e baixar o novo `model.pt`.

O log de adaptação precisa conter **somente normais confirmados**. Anomalias no
arquivo ensinam o autoencoder a reconstruir o túnel como legítimo. A adaptação
separa domínios entre treino e validação, ajusta o scaler no treino, escolhe o
melhor checkpoint pela validação e recalcula o P99 nela. Não produz acurácia de
teste: isso exige dados independentes. O
[protocolo completo](fine-tuning.md) tem os detalhes. A aba traz um log normal
pronto para testar (`scripts/demo/normal-example.txt`, 600 domínios únicos do
laboratório).

O v2, treinado só com o laboratório, sinaliza quase todos os nomes reais
populares; o v3 foi retreinado com eles, como mostra a seção 3.1 do README. Em
outro ambiente, a adaptação ajusta o modelo a um log normal local; o efeito dela
ainda não foi medido.

![Fluxo da demonstração e da adaptação](figures/demo.png)

## Publicar no Hugging Face Space

O repositório contém `app.py` e os checkpoints; o cartão do Space (título,
`sdk_version` igual ao pin do gradio, Python 3.12) é gerado por
`source/space_bundle.py`, porque o README do GitHub não tem *front matter*.
Para publicar, crie um Space Gradio, monte a pasta
com só o que o app usa (código, checkpoints e exemplos, sem dados nem figuras) e
envie-a com a CLI do Hub:

```bash
./scripts/demo/space-bundle.sh        # gera build/space
hf auth login                         # token do Hub, fora do repositório
hf upload <usuario>/<space> build/space . --repo-type=space --exclude .space-bundle
```

Em vez de `git push`, que levaria o histórico inteiro com PNG, GIF e dados, o
`hf upload` envia só a pasta gerada. A publicação não é automática e depende da
conta do autor; nenhum Space público é presumido na documentação.

## Replay offline no terminal

A classificação de logs, separada do fine-tuning, funciona sem Docker:

```bash
./scripts/demo/demo.sh
LIMIT=2 ./scripts/demo/demo.sh
REPLAY_LOG=data/raw/dnsmasq/dnsmasq.log LIMIT=20 ./scripts/demo/demo.sh
```

O exemplo versionado (`scripts/demo/replay-example.txt`) contém nove consultas
do teste, nos três formatos de log, e inclui um falso positivo conhecido. Use
`--json` para obter o relatório completo. O replay não usa rótulos nem
recalibra o limiar.
