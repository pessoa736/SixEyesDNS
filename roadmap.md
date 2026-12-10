# Roadmap do SixEyesDNS

## Objetivo e prazo

Concluir o projeto individual da Unidade III de **Aprendizado Profundo
2026.2**, categoria **Autoencoders para Anomalias e Ruído**.

- apresentação presencial: **terça 15/12/2026, 16h50**, no máximo 10 minutos;
- texto no repositório, lido na `master`: 15/12/2026;
- demonstração prática pela **página estática no GitHub Pages** (bloco 4);
  capturas de tela e o PDF offline ficam como plano B.

O requisito acadêmico está em
[doc/info/Descricao_do_Trabalho.md](doc/info/Descricao_do_Trabalho.md).

## Estado atual

A `master` tem o texto do dataset-v2 (PR #2, mergeada) e o PDF da apresentação
de 03/12 (12 slides). A suíte da `master` tem **4 erros** desde o commit
`024b850`: o README perdeu o front matter do Space e
`tests/test_space_bundle.py` depende dele (286 testes passam; medido em
09/12/2026). O trabalho do modelo v3 acontece na branch `v3-nomes-reais`.

![Fases do projeto](doc/figures/roadmap.png)

| Fase | Estado | O que falta |
|---|---|---|
| 1 — Estrutura e schema | concluída | — |
| 2 — Dados | dataset-v2 versionado; Tranco top-100k baixado (fora do Git) | bloco 1 (dataset-v3) |
| 3 — Modelos, treino e avaliação | v2 concluída; v3 em prévia | blocos 1 e 2 |
| 4 — Demonstração | Gradio local pronto; Space não publicado | bloco 4 (página estática) |
| 5 — Relatório e apresentação | texto e PDF do v2 na `master` | blocos 3, 5 e 6 |
| 6 — Robustez | v2 sem variância | blocos 1 (seeds do v3) e 8 |

## Decisões do autor

**24/11/2026:** o professor lê a `master`; Docker, geração do dataset e treino
não entram na apresentação; o autor quer defender o híbrido pela hipótese de
que mais informação para reconstruir ajuda a achar suspeitas (ver
[Hipótese do híbrido](#hipótese-do-híbrido)).

**09/12/2026:**

- o detector precisa aceitar **domínios famosos como normais**; reavaliar e,
  se preciso, remodelar;
- a apresentação tem **menos slides** e cabe com folga em 10 minutos;
- a demonstração é **estática** e roda no GitHub;
- **todos os gráficos** entram no README e na apresentação; os scripts de
  gráficos são refeitos, com métricas novas;
- depois: atualizar o site pessoal e mandar ao Drive um guia resumido de como
  apresentar de forma formal;
- as partes deste roadmap são executadas por sessões automáticas a cada 5
  horas (o intervalo de reset do limite de uso), na branch `v3-nomes-reais`;
  a `master` e o site só mudam com o merge do autor.
- do kanban do autor: memes e JJK limitados a 5% do treino.
- uma função pretendida do modelo é ficar ligado a um DNS, lendo o log e
  avisando o suporte; a demo estática simula isso (monitor ao vivo).

## Modelo v3: diagnóstico e plano (09/12/2026)

### Por que o v2 recusa nomes famosos

O CharAE e o HybridAE do v2 têm um **gargalo global**: a sequência inteira de
64 posições vira um vetor de 16 dimensões e volta. Treinados só com o
vocabulário fechado do laboratório (sete zonas fictícias, cerca de 3.200
etiquetas únicas), eles aprendem **moldes de nomes inteiros**. Um nome nunca
visto, como `google.com`, é mal reconstruído do começo ao fim, seja ele natural
ou aleatório: o modelo é um detector de **novidade**, não de **aleatoriedade**.
Por isso 99,9% dos nomes do Tranco são sinalizados (medido em 24/11).

Foram testadas as duas metades do problema, separadas:

1. **Dados:** os normais de treino passam a incluir nomes reais (Tranco),
   divididos por **marca** (`google.com` e `google.com.br` no mesmo split),
   para medir em marcas nunca vistas.
2. **Arquitetura e score:** um autoencoder **mascarado** (*blind-spot*, como
   no Noise2Void e em Laine et al. 2019) reconstrói cada caractere só pelos
   vizinhos, sem vê-lo, com o score como **surpresa total** do nome (soma da
   entropia cruzada por caractere, em bits).

### Prévia (não versionada, uma seed)

Scripts e saídas fora do repositório, em `~/.hermes/sixeyes-v3/`
(`proto_v3.py`, `proto_rescore.py`, `proto_charae_full.py`, `proto_out/`,
`charae_mix_full/`). Split por marca: 17.969 nomes do Tranco no treino, 5.916
na validação, 6.113 de teste nunca vistos (ranks 1 a 30.000), 213 deles no
top-1000, mais 3.000 da cauda (ranks 50.001 a 100.000). "Enxerto" = as
suspeitas do teste com a zona trocada por um domínio real não visto (TLD real,
para o TLD não virar atalho). Limiar P99 dos normais da validação de cada
regime. O CharAE com Tranco usou o `source.train` do repositório (3.000 épocas
no máximo, paciência 200; parou na época 464, melhor na 264); os blind-spot
usaram paciência 30.

| Sistema | FPR Tranco não visto | FPR top-1000 | Recall lab | Recall enxerto | Famosos aceitos |
|---|---:|---:|---:|---:|---:|
| CharAE v2 (checkpoint atual) | 99,9% | 100% | 0,990 | 1,000 | 0/20 |
| DenseAE v2 (checkpoint atual) | 44,0% | 43,2% | 0,310 | 0,313 | 10/20 |
| Blind-spot, só laboratório, soma | 97,8% | 93,4% | 0,950 | 1,000 | 0/20 |
| Blind-spot, lab + Tranco, média | 1,3% | 0,0% | 0,413 | 0,549 | 19/20 |
| Blind-spot, lab + Tranco, soma | 0,9% | 0,0% | 0,869 | 0,989 | 20/20 |
| **CharAE, lab + Tranco, score do repositório** | **0,9%** | **0,0%** | **0,949** | **0,987** | **20/20** |

Leitura, ainda como hipótese:

- **o que resolve são os dados.** O CharAE atual, sem mudar uma linha da
  arquitetura nem do score, retreinado com nomes reais aceita os 20 famosos e
  tem o mesmo FPR do melhor blind-spot com recall maior (0,949 contra 0,869;
  `dictionary` e `hex` em 1,00). O diagnóstico do gargalo vale para o v2
  treinado só no laboratório; com nomes diversos no treino, o gargalo aprende
  padrões gerais;
- **só a arquitetura não resolve:** o blind-spot só com o laboratório recusa
  93% a 98% dos nomes reais;
- o blind-spot deixa uma leitura útil para o texto: com score médio ele perde
  metade das suspeitas, com a soma não. O limiar da soma fica em cerca de **77
  bits**, e os falsos negativos dele são das famílias que levam poucos bits por
  consulta (`short`, `dictionary`, `hex` de 16 caracteres). No CharAE com
  Tranco, o que escapa é sobretudo `short` (recall 0,76);
- com nomes reais o CharAE sobreajusta cedo: a perda de validação sobe depois
  da época 264 enquanto a de treino continua caindo; o early stopping segura;
- os falsos positivos em nomes reais do blind-spot são punycode (`xn--`), nomes
  longos concatenados, hashes hexadecimais e nomes com cara de DGA (os do
  CharAE ainda não foram listados).

**Decisão de plano (09/12, depois do CharAE completo):** a solução mais simples
vence. O v3 mantém as arquiteturas do v2 e troca os **dados**; o BlindSpotAE
vira comparação opcional, no fim da fila do bloco 1. Nada disso vai para o
README antes do bloco 1, com o pipeline do repositório e várias seeds.

### Decisões pendentes do autor

Responder por número. Sem resposta, as sessões automáticas seguem o padrão.

1. Adotar como v3 o CharAE e o HybridAE do v2 **retreinados com nomes reais**
   se o go/no-go do bloco 1 passar, com o BlindSpotAE só como comparação
   opcional. **Padrão: sim.**
2. Manter os nomes do Tranco fora do Git (versionar só contagens, ID da lista,
   sha256 e o script que baixa). **Padrão: sim.**
3. Ativar o GitHub Pages do repositório com origem GitHub Actions para a demo
   estática. **Padrão: sim** (é reversível nas configurações do repositório).
4. "Memes e JJK em 5% do treino": cada perfil limitado a 5% dos normais do
   treino, ou os dois somados. **Padrão: cada um.**
5. Uma lista de nomes conhecidos (*allowlist*) na demo. **Padrão: não**; o
   veredito vem só do modelo, e o rank do Tranco aparece como informação.
6. Apagar `oryx-build-commands.txt`. **Padrão: manter** até resposta.
7. Site pessoal: PR aberta e merge pelo autor. **Padrão: sim**, sem merge
   automático.

## Pendências em ordem de execução

Todos os itens em aberto estão aqui, uma vez só. Ao concluir um item, mova-o
para a fase de origem em [Histórico por fase](#histórico-por-fase). As sessões
automáticas pegam o primeiro item aberto cujo bloco não dependa do autor.

**Ponto de corte:** se o bloco 1 não confirmar o v3 até **sábado 12/12, 23h59**,
o v2 segue como modelo principal e os blocos 3 a 6 são feitos sobre ele, com o
v3 citado só como próximo passo.

### 0. Consertar a `master`

- [ ] Fazer `source/space_bundle.py` gerar o front matter do Space (title, sdk,
      `sdk_version` igual ao pin do gradio, `app_file`...) em vez de lê-lo do
      README, que o autor deixou sem ele em `024b850`, e ajustar
      `tests/test_space_bundle.py`. Hoje a suíte tem 4 erros.
- [ ] Apagar `oryx-build-commands.txt` (artefato do Codespaces) se o autor
      confirmar que não usa; renomear `doc/Descrio_do_Trabalho.pdf` para
      `doc/info/Descricao_do_Trabalho.pdf`.

### 1. Dataset-v3 e modelo v3 (GPU)

- [ ] `source/real_names.py` + `scripts/data/fetch-tranco.sh`: baixa a lista
      `JZW4Y` (top 100.000, pública por ID), confere o sha256 e monta o
      dataset-v3 **sem Docker**: dataset-v2 versionado + nomes do Tranco como
      normais (ranks 1 a 30.000), split por marca com hash sha256 da etiqueta
      registrável, memes (`normal_meme`) e JJK (`normal_jjk`) limitados a 5% dos
      normais do treino cada (pedido do autor), suspeitas **enxertadas** sob
      domínios reais não vistos na validação e no teste, e um teste que
      garante que nenhum TLD separa as classes. Saída em
      `data/processed/v3/`, ignorada pelo Git (licenças dos provedores);
      versionado só o `summary.json` com contagens, ID da lista e sha256.
      Metadados de auditoria em arquivo separado das features (antigo item de
      separar features e metadados).
- [ ] Treinar no v3, numa **fila única** em segundo plano para a GPU não ficar
      parada entre sessões, nesta ordem: CharAE com seeds 42, 43 e 44 (cerca
      de 25 min cada: na prévia parou na época 464 a 3,3 s/época); HybridAE
      com seeds 42, 43 e 44; DenseAE seed 42. `--fresh`,
      `HSA_OVERRIDE_GFX_VERSION=10.3.0`, temperatura da GPU sob vigilância (87
      °C no *hotspot* em 09/12). Substitui o antigo item de repetir o treino com
      várias seeds e o de comparar CharAE e HybridAE com várias seeds.
- [ ] Opcional, só depois da fila acima: `BlindSpotAE` em `source/models.py`
      (modo `masked`, arquitetura `blind-spot-v1`; código da prévia em
      `~/.hermes/sixeyes-v3/proto_v3.py`): pilhas causais dilatadas feitas como
      deslocamento + `Linear` (a `nn.Conv1d` dilatada levou 17 s/época na
      prévia, com a GPU dividida, contra 1 s/época sozinha da versão com
      `Linear`; comparação não controlada), teste da propriedade *blind spot*
      e score em bits, para fechar o 2×2 arquitetura × dados com o pipeline do
      repositório.
- [ ] **Go/no-go do v3** (até 12/12, 23h59): adotar se, na média das seeds e
      com o limiar P99, o FPR em marcas do Tranco nunca vistas for ≤ 2%, o
      recall nos enxertos ≥ 0,95 e o recall nas suspeitas do laboratório ≥
      0,80. Registrar a decisão aqui e em `results/evaluation/`.

### 2. Avaliação e métricas (CPU)

- [ ] Estender `source/evaluate.py` aos conjuntos do v3: normais do
      laboratório, Tranco não visto (top-1000, ranks 1 a 30.000, cauda),
      suspeitas do laboratório e enxertos. Métricas: precisão, recall, F1,
      FPR, ROC-AUC, PR-AUC, **pAUC até FPR 1%**, **recall a FPR fixa** (0,1% e
      1%), **alertas por 10 mil consultas** em prevalências realistas,
      **intervalos de confiança** (Wilson para proporções; bootstrap agrupado
      por domínio, 1.000 reamostragens, para AUC), **média ± desvio entre
      seeds** e **McNemar pareado** CharAE v3 × HybridAE v3 no mesmo teste.
- [ ] `source/external_check.py` passa a avaliar o v3 e os enxertos, com o
      controle que reproduz o `metrics.csv`.

### 3. Gráficos refeitos

- [ ] Um módulo de figuras com estilo único (paleta Okabe-Ito, a mesma cor por
      sistema em todas as figuras, fonte ≥ 11 pt no projetor, título que diz a
      conclusão), uma figura por pergunta: pipeline v3; arquiteturas (com o
      BlindSpotAE, se ele for treinado); curvas de treino de todas as seeds; ROC
      com FPR em escala log e PR; distribuições de score com o limiar (normais
      do lab, Tranco, suspeitas, enxertos); FPR em nomes reais antes × depois,
      com IC; recall por família com IC; recall × FPR por limiar com o P99
      marcado; alertas por 10 mil consultas × prevalência; mapa de surpresa por
      caractere (`google.com` × payload); espaço latente; matrizes de confusão;
      LOFO; ablação da agregação do score; variância entre seeds.
- [ ] `doc/figuras.md` gerado: cada figura com legenda e o CSV de onde vêm os
      números; teste que falha se alguma figura de `doc/figures/` ou
      `results/**` não aparecer no README **e** na apresentação.

### 4. Demonstração estática (GitHub Pages)

Substitui o Space como meio de demonstração. O fine-tuning continua no Gradio
local (`./scripts/demo/gradio.sh`), que também passa a carregar o v3.

- [ ] `python -m source.export_web`: pesos em JSON (float32 em base64),
      vocabulário, limiar e estatísticas do score de cada modelo exportado.
- [ ] `web/` em HTML e JavaScript puros, sem dependência: normalização e
      tokenização portadas de `source/features.py`; inferência do CharAE v2 e do
      CharAE v3 lado a lado (mesma rede, dados diferentes: antes × depois); mapa
      de surpresa por caractere; aba **Analisar log** (antigo item da aba de log
      no Gradio): upload local de `.log`/`.txt` dnsmasq, BIND9 ou Unbound,
      tabela deduplicada por domínio e agregada por zona, ordenada pelo score. O
      log **não sai do navegador**, o que resolve a questão de privacidade do
      Space.
- [ ] Teste de paridade Python × JavaScript (node) em 200 domínios:
      |score_js − score_py| < 1e-4.
- [ ] `.github/workflows/pages.yml` publicando `web/` e Pages ativado com origem
      GitHub Actions ([decisão pendente](#decisões-pendentes-do-autor) 3).
      Endereço esperado:
      <https://pessoa736.github.io/SixEyesDNS/>.

### 5. README (o trabalho escrito)

- [ ] Reescrever com o v3 (ou o v2, se o ponto de corte cair): introdução,
      técnicas, resultados com análise crítica, conclusões e referências novas
      (Vincent et al. 2008 para o autoencoder com ruído; Krull et al. 2019 e
      Laine et al. 2019 só se o BlindSpotAE entrar; Le Pochat et al. 2019).
      Todas as figuras: as principais no corpo e as demais em blocos
      `<details>`. Números conferidos célula a célula contra
      `results/evaluation/metrics.csv` (tolerância 5e-5). Link para a demo.

### 6. Apresentação (≤ 10 minutos)

- [ ] `source/slides.py`: gera `doc/apresentacao.pdf` (Matplotlib, 16:9) lendo os
      números de `results/`: **8 slides** (título; problema; dados, com os nomes
      reais; modelos; resultado no laboratório; nomes reais antes × depois;
      demo; limites e conclusões) e um **apêndice** com todas as figuras, só
      para perguntas.
- [ ] Reescrever `doc/roteiro-apresentacao.md`: fala por slide com tempo
      (total ≤ 9 min 30 s), plano B (capturas da demo e PDF offline) e
      perguntas prováveis. Inclui o antigo item do plano B.

### 7. Entrega

- [ ] Abrir a PR `v3-nomes-reais` → `master` e pedir a revisão do autor; o
      merge é dele, até **segunda 14/12, 22h** (o professor lê a `master` em
      15/12).
- [ ] Conferir a planilha da turma: a linha de 24/11/2026 traz o título
      aprovado, a categoria, o link e o status "Aprovado", com uma célula vazia
      entre "Outro" e o link.
- [ ] Sugerir, sem executar, os comandos `gh repo edit` e a criação da tag
      `entrega-u3` no dia da entrega.
- [ ] Site pessoal (`pessoa736.github.io`): entrada do SixEyesDNS em
      `src/data/projects.json` (área "ia e redes", links para o repositório, a
      demo e o PDF), feita num `git worktree` a partir de `origin/main`, porque
      o clone local tem trabalho da galeria sem commit. PR no repositório do
      site; o merge, que publica, é do autor.
- [ ] Guia resumido da apresentação formal (docx com as regras de formatação do
      autor) na pasta do Drive "UFRN 2026.2 – entregas": versão 1 depois do
      bloco 6, versão final na segunda 14/12.

### 8. Robustez (depois da entrega)

- [ ] Passar `weights_only=True` explícito nos `torch.load`
      (`source/scoring.py`, `source/train.py`) e padronizar os imports de
      `scoring.py` com `finetune.py`.
- [ ] Configurar CI no GitHub Actions para a suíte (o workflow do Pages do
      bloco 4 não roda testes).
- [ ] Medir se refazer o `StandardScaler` só com o log de adaptação
      (`source/finetune.py`) desloca a entrada em relação aos pesos treinados.
      **Hipótese, não medida.**
- [ ] Verificar a origem do falso positivo `normal_jjk` nos treinos CUDA (A100,
      NPAD; jobs 2247654 e 2247952) com várias seeds por backend. Nenhum texto
      deve apontar o backend como causa.
- [ ] Avaliar mais de um split para medir a sensibilidade aos cortes.
- [ ] Ramo com informação que não deriva do nome: comportamento por cliente e
      domínio-pai numa janela (taxa de consultas, subdomínios únicos, rcode).
      É o caminho para os túneis de poucos bits por consulta (`short`,
      `dictionary`).
- [ ] Serviço de alerta ao lado do resolvedor (`source/monitor.py`): acompanha
      o log como o monitor da demo, usa o mesmo modelo e a mesma regra por zona
      e manda o aviso para um canal do suporte (webhook do Discord ou do Slack,
      ou e-mail). Antes, avaliar a regra de agregação com logs rotulados (taxa
      de alertas falsos por hora e atraso até o alerta), porque hoje ela não é
      medida. Substitui o antigo item do modo ao vivo para log do dnsmasq.

### 9. Despriorizado

Mantidos para registro; não bloqueiam a entrega.

- [ ] Publicar o Space no Hugging Face (`hf auth login` e `hf upload
      <usuario>/<space> build/space . --repo-type=space --exclude
      .space-bundle`). **Substituído** pela página estática (09/12/2026).
- [ ] Verificar o Space publicado (o pacote já foi verificado localmente em
      24/11/2026, com Python 3.14.10 e não o 3.12 do projeto).
- [ ] Medir se o fine-tuning com nomes do Tranco resolve os nomes reais sem
      retreinar. Perdeu prioridade: o v3 treina com eles.
- [ ] Lista Tranco **filtrada** (Google Safe Browsing; exige conta gratuita).
- [ ] Dataset gerado pelo laboratório Docker com o perfil `normal_tranco`
      (antigo dataset-v3 via gerador); o v3 offline do bloco 1 o substitui.
- [ ] Documentar a alternativa dentro da rede Docker se a porta do host não
      funcionar.

## Hipótese do híbrido

Hipótese do autor: dar mais informação ao autoencoder para reconstruir aumenta
a capacidade de separar domínios suspeitos. **Resultado no dataset-v2**
(20.000 registros, retreino completo até o early stopping, 24/11/2026; uma
seed, um split — ver blocos 1 e 8 para variância):

- O teto de ROC-AUC 1 saiu do teste: CharAE 0,9997, HybridAE 0,9993 (teste por
  registro, limiar P99). Os dois se separam de verdade, e **nenhum dos dois é
  estritamente melhor**:
  - **CharAE tem recall maior:** 0,9921 contra 0,9808 do HybridAE (28 falsos
    negativos a menos).
  - **HybridAE tem metade do FPR:** 0,0055 contra 0,0109 — 14 domínios
    `normal_hard` sinalizados por engano, contra 28 do CharAE; os dois erram
    exclusivamente em hashes de CDN (`results/evaluation/false_positives.csv`).
  - **HybridAE generaliza melhor:** a razão entre o FPR do teste e o do treino
    é 0,76× (sem sinal de sobreajuste) contra 3,02× do CharAE
    (`results/evaluation/overfitting.csv`).
- A ablação de λ (`results/evaluation/ablation.md`) mostra a troca: λ=0,25 dá
  o maior recall (0,9953) com FPR 0,0105; λ=1 (o padrão) reduz o FPR para
  0,0054 ao custo de recall 0,9807; λ=4 leva o FPR a 0,0031 mas o recall cai
  para 0,8715. Mesmo λ=0 (só o erro lexical do encoder híbrido, sem usar o
  ramo numérico no score) já tem menos FPR que o CharAE treinado separado
  (0,0070 contra 0,0109): o ganho de generalização parece vir do treino
  conjunto do encoder, não da soma do erro numérico ao score.
- Isso não confirma a hipótese original (mais informação → mais recall): os
  42 atributos continuam derivados do domínio, e o HybridAE tem recall menor,
  não maior. O que o treino conjunto parece trazer é regularização: o híbrido
  erra metade dos falsos positivos do CharAE nos mesmos hashes de CDN difíceis,
  e generaliza melhor do treino para o teste. A escolha entre os dois depende
  de priorizar recall (CharAE) ou FPR/estabilidade (HybridAE).
- **Limites desta leitura:** uma seed, um split, um checkpoint por modo. Os
  blocos 1, 2 e 8 listam o que falta para uma conclusão robusta (múltiplas
  seeds e splits, intervalo de confiança).

Histórico desta hipótese: o dataset-v1 (9.911 registros, 100% das suspeitas em
`.tunnel`) tinha ROC-AUC 1 nos dois modelos e não permitia comparação; uma
prévia sem Docker, não versionada, já indicava que o teto sumia com o gerador
novo, mas não tinha convergido (early stopping não disparado em 800 épocas).

## Utilidade e limites de uso

Avaliação de 24/11/2026 (números do HybridAE no teste do dataset-v2, P99; o
resto é inferência, marcada como tal).

- **Medido:** FPR 0,55% por registro e 1,17% por domínio único (14 de 1.194
  normais); precisão esperada 0,64 a 1% de suspeitas e 0,15 a 0,1%. O modelo
  vê só o nome da consulta, sem volume, frequência por zona, tamanho de
  resposta nem timing. Tudo sobre tráfego sintético.
- **Faz sentido:** caça retroativa em logs de resolvedor (revisão humana
  sobre os N domínios únicos de maior score); um sinal dentro de um pipeline
  maior (SIEM, Zeek, Suricata), combinado com contagem de subdomínios por
  zona; baseline por rede via fine-tuning com log normal, mais plausível em
  redes pequenas e homogêneas (laboratório, filial, IoT, honeypot; inferência);
  ensino e pesquisa, pelo mapa de erro por caractere; e, como extensão não
  testada, detecção de DGA.
- **Não usar:** bloqueio automático sem revisão, única camada de defesa, ou
  rede grande e heterogênea sem recalibração.
- **Medido depois:** tratados como normais, 1.999 (CharAE), 1.998 (HybridAE) e
  1.218 (DenseAE) dos 2.000 nomes mais populares do Tranco são sinalizados
  (`python -m source.external_check`). Sem adaptação a normais do ambiente, o
  detector base não serve em nomes reais, o que torna o fine-tuning condição de
  uso. Ainda não medi se ele resolve; o v3 (bloco 1) troca essa aposta por
  treinar com nomes reais.

## Critérios de aceitação

- [x] `./scripts/data/process-data.sh` roda do zero e falha em caso de
      interseção (verificado com os logs reais, saída fora de `data/processed/`;
      `split_dataset` verifica a interseção em tempo de execução).
- [x] `python -m source.train --mode lexical|semantic|hybrid` roda em CPU em
      poucos minutos com o dataset versionado (100 épocas do híbrido: 121 s).
- [x] `python -m source.evaluate` roda em CPU no dataset mínimo e no dataset
      versionado.
- [x] `pytest` passa (271 testes em 24/11/2026).
- [x] Nenhuma feature usa `label`, `family`, `query_type`, `seed`, IP ou
      cliente.
- [x] O README não contém métricas inventadas (as tabelas de resultados foram
      conferidas célula a célula contra `results/evaluation/metrics.csv`).
- [x] O texto cobre introdução, técnicas, resultados, análise crítica e
      conclusões.
- [x] A demo funciona ao vivo ou em replay offline (replay verificado).
- [ ] A `master` contém o README com as cinco partes e a demonstração estática
      responde no GitHub Pages.

## Histórico por fase

Itens concluídos, na ordem das fases. O que está em aberto fica em
[Pendências](#pendências-em-ordem-de-execução).

### Diagnóstico concluído

- [x] Confirmar que o repositório usa `source/`, não `src/`.
- [x] Localizar o gerador em `docker/generator/gerador_queries.py`.
- [x] Confirmar que o dataset versionado possui 50.000 registros.
- [x] Regenerar o dataset limpo com 10.000 consultas do laboratório ampliado.
- [x] Confirmar 42 atributos lexicais e 58 colunas no schema da época (hoje o
      `dataset.csv` tem 59, com `profile`).
- [x] Confirmar que `.test` é removido da coluna de domínio processada.
- [x] Confirmar ausência de interseção de domínios entre os splits atuais.
- [x] Identificar somente 126 domínios normais únicos no gerador atual.
- [x] Identificar log concatenado: 60.000 consultas para 50.000 rótulos.
- [x] Identificar que o casamento atual usa domínio e tipo, sem timestamp.
- [x] Planejar e implementar serviços fictícios, Nginx e dashboard local.
- [x] Ampliar famílias sintéticas e perfis normais difíceis sem tráfego externo.
- [x] Confirmar funcionamento da porta `127.0.0.1:6767` com uma ferramenta DNS
      disponível (consulta crua UDP/TCP; no Docker Desktop foi preciso ligar o
      dnsmasq à rede de borda `lab-edge`, pois portas de containers presos só
      à rede interna não chegam ao host).

### Fase 1 — Estrutura e schema

Status: **concluída**; modelos retreinados sem os indicadores de tipo DNS.

- [x] Trabalhar na branch `ajustes-u3`.
- [x] Manter os módulos executáveis com `python -m source.<modulo>` nos
      scripts de treino e plotagem.
- [x] Manter `source/features.py` como origem dos atributos usados no treino.
- [x] Adicionar `source/__init__.py`.
- [x] Consolidar completamente em `source/features.py` a normalização,
      tokenização, vocabulário e os 42 atributos numéricos.
- [x] Separar explicitamente features e metadados.
- [x] Rejeitar automaticamente `label`, `family`, `query_type`, `seed`, IP e
      cliente na matriz de entrada.
- [x] Remover os indicadores de tipo DNS (`is_A`, `is_TXT` etc.) das features,
      pois derivam de `query_type`, que é metadado; retreinar os modelos após
      a correção.
- [x] Fazer `process_raw.py` e `split_dataset.py` funcionarem com
      `python -m source.<modulo>`.
- [x] Adicionar `--holdout-family`.
- [x] Expandir `summary.json` com linhas e domínios únicos por split, classe e
      família.
- [x] Adicionar testes de determinismo, ausência de metadados e ausência de
      interseção.
- [x] Mover `VL.py` para `scripts/check_env.py`.
- [x] Fixar dependências e incluir pytest, scikit-learn e matplotlib quando
      realmente usados.

### Fase 2 — Dados

Status: **concluída**; laboratório, gerador, alinhamento, regeneração e
retreino (Fase 3) feitos em 24/11/2026. O dataset-v3 com nomes reais e a
separação de features e metadados estão no bloco 1.

- [x] Corrigir o alinhamento entre logs e rótulos e documentar o tratamento de
      execuções concatenadas e duplicadas (`source/process_raw.py`: casa por
      servidor-alvo, IP do gerador, janela de tempo e `(query, tipo)`; falha em
      rótulos concatenados ou conflitantes; relatório em `alignment.json`).
- [x] Alinhar README, compose e scripts quanto a `QUERY_COUNT`,
      `ANOMALY_RATE` e `SEED`.
- [x] Decidir se o dataset versionado será regenerado. **Decisão do autor
      (24/11/2026): regenerar**, com um laboratório mais completo e variado
      (bloco 3 das pendências da época), em commit separado. O alinhamento novo gera 10.000
      linhas em vez de 9.911 (as 89 que faltam são normais), mas os splits com
      seed 42 mudam, o que invalida os checkpoints atuais e a release
      `hybrid-v1`; regenerar exige retreinar os três modelos (viável com a
      GPU) e reavaliar.
- [x] Controlar o atalho do sufixo `.tunnel` (`python -m source.suffix_control`;
      resultado em `results/evaluation/suffix_control.csv`). No dataset, 100%
      das 4.977 linhas suspeitas terminam em `.tunnel` e nenhuma das 4.934
      linhas normais contém `tunnel` (`docker/generator/gerador_queries.py:300-303`).
      Medido no teste, com o P99 de cada checkpoint: o sufixo **não é
      necessário** (trocar `.tunnel` por sufixos de aparência normal mantém o
      recall do CharAE e do híbrido em 1,0000 nas cinco famílias; o do DenseAE
      cai de 0,5592 para 0,4644), mas é **suficiente** (acrescentar `.tunnel`
      aos 440 domínios normais do teste leva o FPR do CharAE de 0,0000 para
      0,8341 e o do híbrido de 0,0159 para 0,4773). O detector reage ao
      payload, mas também a qualquer trecho nunca visto no treino, o que
      combina com os falsos positivos de hash de CDN.
- [x] Adicionar fonte opcional local `data/external/tranco_top.csv`, ignorada
      pelo Git, com fallback interno (`docker/generator/external_domains.py`;
      sem o arquivo a saída do gerador é idêntica à anterior; o download é
      manual e a fonte deve ser citada).
- [x] Adicionar normais difíceis com subdomínios semelhantes a hashes de CDN.
- [x] Adicionar anomalias de baixa entropia, labels curtos e codificações mistas.
- [x] Registrar sequência, timestamp UTC, serviço e perfil no arquivo de
      rótulos para auditoria sem usá-los como features.
- [x] Adicionar Nginx, API fictícia e dashboard local de coleta.
- [x] Adicionar aplicações backend sintéticas e telemetria de requisições.
- [x] Manter o tráfego sintético, local e em `.test`.
- [x] Adicionar BIND9 autoritativo (zona `test.` e reversa), resolvedor
      Unbound e DHCP Kea ao laboratório.
- [x] Distribuir as consultas do gerador por múltiplos servidores DNS com
      pesos (`DNS_TARGETS`), tipos ponderados por classe, reversas PTR e
      jitter determinístico.
- [x] Ler logs do dnsmasq, do BIND9 e do Unbound no `process_raw.py`
      (múltiplos `--log`).
- [x] Ampliar o dashboard com consultas por servidor, por tipo, por minuto,
      falhas DNS e tabela de infraestrutura.
- [x] Gerar as anomalias sob zonas e sufixos de aparência normal, em vez de
      sempre `.tunnel` (`docker/generator/traffic_profiles.py`): 70% imitam a
      infraestrutura normal (`api.orbita`) e 30% usam uma zona própria
      (`syncfeed`).
- [x] Corrigir a família `low_entropy` do gerador: o padrão repetido agora é
      sorteado e a família passou de 8 domínios únicos em 989 linhas para 699
      em 700 (`tests/test_traffic_profiles.py`). Foram criadas as famílias
      `dictionary` (palavras do vocabulário normal) e `short` (payload curto), e
      payloads longos podem ir em duas etiquetas.
- [x] Regenerar e versionar `data/processed/` com o gerador novo e o
      alinhamento corrigido (24/11/2026): `QUERY_COUNT=20000`,
      `ANOMALY_RATE=0,15` (também os novos padrões do `docker-compose.yml`),
      `SEED=42`. Dataset-v2: 20.000 registros, 10.971 domínios únicos, nenhum
      contém `tunnel`; alinhamento 20.000/20.000, sem lacunas. Os logs do
      dataset-v1 ficam em `data/raw/archive/dataset-v1-2026-11-13/` (fora do
      Git). O `docker-compose.yml` precisou de dois ajustes para subir no
      Linux: `dockerfile:` em minúscula em cada `build:` (o compose procurava
      `Dockerfile`) e os serviços dnsmasq/BIND9/Unbound passaram a criar o
      próprio log no bind mount antes de trocar de usuário (senão o daemon não
      conseguia escrever nele); o BIND9 também precisou de `named -u named`.
- [x] Versionar `data/processed/alignment.json` junto com o dataset
      regenerado (sem lacunas: `labels_without_log: 0`, `sequence_gaps: 0`).
- [x] Baixar o ranking Tranco (lista padrão, ID `JZW4Y`, 24/11/2026, ranks 1 a
      10.000, 9.998 nomes válidos) para `data/external/tranco_top.csv`, fora do
      Git, e registrar ID, janela, provedores e filtros em
      `data/external/README.md`. A lista filtrada exige conta (bloco 9).

### Fase 3 — Modelos, treino e avaliação

Status: **concluída**; treino lexical, semântico (DenseAE) e híbrido,
baselines, avaliação completa e retreino no dataset-v2 implementados.

- [x] Implementar `DenseAE` para 42 atributos e score MSE (modo `semantic`).
- [x] Implementar submodelo lexical independente com tokens, convoluções e
      reconstrução de caracteres.
- [x] Implementar `HybridAutoencoder` com score combinado CE/MSE.
- [x] Implementar `source/train.py` com seed 42, Adam e treino somente com
      exemplos normais; GPU como caminho padrão e CPU como fallback automático
      (`--device auto`: NVIDIA/CUDA ou AMD/ROCm, caindo para CPU quando não há
      GPU disponível, sem erro e sem configuração).
- [x] Permitir os modos `lexical`, `semantic` e `hybrid` por CLI.
- [x] Permitir inicializar o encoder híbrido com o checkpoint lexical
      pré-treinado.
- [x] Combinar no treinamento o erro lexical CE e o MSE numérico por
      `z(CE) + lambda*z(MSE)`, com `lambda` configurável.
- [x] Salvar checkpoint, histórico, métricas, scaler, vocabulário e limiar.
- [x] Gerar automaticamente gráficos ao terminar os wrappers de treinamento.
- [x] Corrigir o plot lexical para mostrar erro por posição de caractere e o
      plot híbrido/semântico para mostrar erro numérico.
- [x] Organizar os scripts em `data/`, `model/`, `evaluate/`, `test/`, `lab/`
      e `env/`.
- [x] Implementar `source/scoring.py` com limiar P99 e melhor F1 calibrados
      somente na validação.
- [x] Implementar baselines de entropia e Isolation Forest
      (`source/baselines.py`).
- [x] Implementar `source/evaluate.py` com métricas, figuras, prevalência,
      recall a FPR de 1% e recall por família.
- [x] Reportar precisão, recall, F1, FPR e ROC-AUC além da acurácia, com
      curvas ROC e precisão-recall (`results/evaluation/`).
- [x] Reportar métricas por registro e por domínio único; investigar os
      falsos positivos por domínio (no dataset-v2, limiar P99: HybridAE erra
      14 domínios `normal_hard`, CharAE erra 28, ambos só hashes de CDN).
- [x] Avaliar leave-one-family-out sem escolher limiar no teste.
- [x] Adicionar explicabilidade por atributo e por caractere
      (`source/explain.py`).
- [x] Testar shapes, parâmetros, treino de uma época e avaliação em dataset
      mínimo.
- [x] Gerar tabela de ablação em `results/` (`results/evaluation/ablation.md`).
- [x] Corrigir os rótulos das perdas nos gráficos: CE no lexical, MSE no
      semântico e perda combinada no híbrido.
- [x] Exibir matrizes de confusão com contagens e percentuais por classe,
      com texto legível sobre células escuras.
- [x] Adicionar zoom próximo ao limiar nas distribuições de score, com eixo
      comum entre validação e teste e contagem dos pontos fora do recorte.
- [x] Verificar a correspondência entre scores salvos e rótulos do split
      (ordem e quantidade) antes de plotar as distribuições.
- [x] Marcar a melhor época (checkpoint) nos gráficos de perda e adicionar
      zoom do trecho final do treinamento.
- [x] Reorganizar `test-samples.png`: menos exemplos por figura, escala de
      cores comum, erro por caractere e numérico no híbrido e sem
      reconstrução textual no modo semântico.
- [x] Versionar a avaliação completa em `results/evaluation/` (22 artefatos),
      para que os números do README sejam verificáveis.
- [x] Retreinar os três modelos sobre o dataset-v2 e reavaliar (24/11/2026):
      `--fresh`, até 3.000 épocas; early stopping disparou no CharAE (2.955,
      melhor 2.755) e no HybridAE (2.770, melhor 2.570); o DenseAE rodou as
      3.000 sem parar. Reconferidas célula a célula as tabelas do README contra
      `results/evaluation/metrics.csv`. Os checkpoints do dataset-v1 ficam no
      histórico do git; backups locais em `*.pt.bak` (fora do Git).
- [x] Medir o detector em nomes reais (`source/external_check.py`,
      `tests/test_external_check.py`, `results/evaluation/external_check.csv`,
      24/11/2026): com o top-2000 do Tranco tratado como normal, o CharAE
      sinaliza 1.999, o HybridAE 1.998 e o DenseAE 1.218, contra 28, 14 e 13 dos
      1.194 domínios normais do teste (o controle reproduz o `metrics.csv` por
      domínio). Com o TLD trocado por uma zona do laboratório: 95,8%, 88,1% e
      25,9%. Os ranks 2.001 a 4.000 (`--skip 2000`) dão o mesmo padrão.

### Fase 4 — Demonstração

Status: dashboard, replay offline, interface Gradio e fine-tuning normal-only
implementados; o pacote do Space foi verificado localmente e não foi publicado
(substituído pela página estática do bloco 4). O app foi verificado por HTTP e
pelos eventos de classificação e
adaptação da API. O fine-tuning separa domínios, preserva o modelo base e não
declara métricas sem teste independente.

- [x] Criar `source/demo.py` usando a mesma normalização e features do treino.
- [x] Criar `scripts/demo/demo.sh`.
- [x] Criar `app.py` e `source/gradio_demo.py` com consulta manual, seleção dos
      três modelos, heatmap e relatório JSON para o Space.
- [x] Implementar `source/finetune.py` com confirmação normal-only, split por
      domínio, scaler de treino, melhor checkpoint e P99 de validação; oferecer
      download sem alterar o checkpoint base.
- [x] Documentar aplicações reais e os limites de produção em
      `doc/aplicacoes.md` e o protocolo em `doc/fine-tuning.md`.
- [x] Implementar `--replay <log>` para apresentação sem Docker, incluindo um
      exemplo versionado em `scripts/demo/replay-example.txt` e saída JSON.
      Atualizado em 24/11/2026 com domínios do dataset-v2 (os antigos, em
      `.tunnel`, não existem mais no split de teste); `source/gradio_demo.py`
      e `scripts/demo/normal-example.txt` também trocaram de exemplos.
- [x] Exibir score, classificação e mapa de erro por caractere.
- [x] Disponibilizar dashboard local em `http://127.0.0.1:8080`.
- [x] Monitorar aplicações, serviços, rotas, erros e latência no dashboard.
- [x] Adicionar gráficos visuais de famílias DNS, aplicações e serviços.
- [x] Simular navegação orgânica somente em sites sintéticos `.test`, com
      sessões, pesos, pausas e telemetria por site.
- [x] Adicionar scripts de teste para pytest, checkpoint e geração de plots.
- [x] Corrigir o `requirements.txt` e montar o pacote do Space. Faltavam
      `scikit-learn` (`source/scoring.py`) e `matplotlib`
      (`source/gradio_demo.py`); o `pytest` foi para `requirements-dev.txt`.
      `./scripts/demo/space-bundle.sh` gera `build/space` (26 arquivos, 3,9 MiB:
      `app.py`, `source/`, os três `model.pt`, os logs de exemplo e o
      `requirements.txt` com o torch de CPU). `tests/test_space_bundle.py`
      falha se algum import de terceiros ficar fora do requirements.
- [x] Definir o mínimo de domínios do fine-tuning. Com 10 domínios únicos a
      validação ficava com 2 e o P99 virava praticamente o máximo. Agora a
      adaptação é recusada abaixo de 50 domínios únicos e avisa (relatório,
      checkpoint e interface) abaixo de 500. A aba traz um log normal de
      exemplo, `scripts/demo/normal-example.txt` (600 domínios únicos).
      Os limites 50 e 500 são heurísticos, não calibrados.

#### Plano da demonstração

![Fluxo da demonstração e do fine-tuning](doc/figures/demo.png)

Prioridade: o `--replay` vem antes do modo ao vivo. A apresentação não pode
depender de daemon Docker funcionando na sala; o replay com um log gravado é
determinístico e reproduzível.

- [x] Monitor ao vivo na página estática (09/12/2026): resolvedor simulado com
      três cenários, regra de alerta por zona, aviso na tela e fila do suporte,
      e acompanhamento do arquivo de log de um resolvedor real no Chrome e no
      Edge (`web/monitor.js`, `tests/test_web_monitor.py`).

### Fase 5 — Relatório e apresentação

Status: **texto concluído** no README (introdução, técnicas, resultados,
análise crítica e conclusões) e roteiro cronometrado com lista de figuras em
[doc/roteiro-apresentacao.md](doc/roteiro-apresentacao.md); o texto do v2 está
na `master`. Faltam o texto e os slides do v3 e o plano B (blocos 5 e 6).

- [x] Organizar o README com Introdução, Desenvolvimento/Técnicas, Resultados,
      Reprodução, Segurança/Ética e Referências.
- [x] Incluir somente números gerados e verificáveis (as tabelas do README e
      do `summary.md` foram conferidas célula a célula contra
      `results/evaluation/metrics.csv`).
- [x] Substituir os diagramas Mermaid por PNGs Matplotlib reproduzíveis:
      pipeline, arquiteturas, treino, roadmap e demonstração/adaptação.
- [x] Manter `source/doc_figures.py` para regenerar as figuras em
      `doc/figures/` sem serviço externo de renderização.
- [x] Criar `doc/roteiro-apresentacao.md` para 10 minutos:
      introdução 1,5; pipeline 2; modelos 2; resultados 3; demo 1,5 (pelo
      Space).
- [x] Listar as figuras necessárias para a apresentação (tabela no roteiro; as
      imagens não foram revisadas visualmente).
- [x] Atualizar referências apenas para fontes realmente utilizadas.
- [x] Versionar os resultados gráficos dos treinamentos lexical, semântico e
      híbrido produzidos localmente.
- [x] Atualizar `.github/copilot-instructions.md`, que descrevia um estado de
      08/11/2026 (50.000 linhas, 60.000 consultas no log, 126 domínios
      normais, branch `ajustes-u3`). Passou a descrever o dataset-v2.
- [x] Enxugar o README (de 251 linhas e 11 KB para 162 linhas e 8 KB; o da
      `master` tem cerca de 39 KB): corpo reorganizado nas seções pedidas pelo
      PDF da disciplina, com o título registrado na planilha, a seção do Tranco
      e o teste com nomes reais. A publicação do Space e o replay foram para
      `doc/demonstracao.md`. As referências "Treino em GPU" (`requirements.txt`)
      e "Escolha do dispositivo" (`device.py`) apontavam para seções que o README
      não tinha; ambas passaram a apontar para "Treino em GPU".

- [x] Reautenticar o `gh`: em 09/12/2026 ele está logado como `pessoa736`
      (escopo `repo`).
- [x] Levar o README novo à `master`: PR #2 mergeada (`b7885e3`). Depois disso o
      autor tirou o front matter do README (`024b850`), subiu o PDF da
      apresentação (`e323dc9`) e ajustou os scripts da demo para o Codespaces
      (`41f6f83`).

### Fase 6 — Robustez (nova)

Status: a regeneração e o retreino (itens abaixo) estão feitos; falta
variância (múltiplas seeds/splits) e CI, nos blocos 1 e 8 das pendências.

- [x] Regenerar `data/processed/` com o alinhamento corrigido e retreinar os
      três modelos (24/11/2026) — ver o histórico das Fases 2 e 3 para os
      números. Isso também fecha o teto de ROC-AUC 1 que impedia comparar
      CharAE e híbrido (ver [Hipótese do híbrido](#hipótese-do-híbrido)).
