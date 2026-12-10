# SixEyesDNS: Detecção de Anomalias em Consultas DNS com Autoencoders para Identificação de Tunelamento e Exfiltração de Dados

- **Disciplina:** Aprendizado Profundo 2026.2, ECT3695, UFRN. Trabalho da Unidade III
- **Categoria do projeto:** Autoencoders para Anomalias e Ruído
- **Autor:** Davi dos Santos Passos, 20250016964
- **Código:** módulos Python em [`source/`](source), rodados com `python -m source.<módulo>`; veja a [seção 4](#4-como-reproduzir)
- **Demonstração interativa:** [página no GitHub Pages](https://pessoa736.github.io/SixEyesDNS/) · interface Gradio local; veja a [seção 5](#5-demonstração-interativa)
- **Apresentação, 8 slides em cerca de 9 min 30 s, mais créditos:** [PDF](doc/apresentacao.pdf) · [roteiro](doc/roteiro-apresentacao.md) · [versão interativa](https://pessoa736.github.io/SixEyesDNS/apresentacao/)

<!-- gerado:destaque -->
> Treinado só com o laboratório sintético, o CharAE sinalizava **99,9%** dos nomes reais nunca vistos. Retreinado com nomes reais, sinaliza **1,3%**, aceita **20 de 20** domínios famosos e encontra **96,8%** dos túneis do laboratório e **99,2%** dos túneis sob domínios reais, no teste do dataset-v3 com a seed 42.
<!-- /gerado:destaque -->

## 1. Introdução

### Problema

O DNS quase sempre atravessa o firewall: toda rede precisa resolver nomes. O
**tunelamento DNS** aproveita isso para esconder dados dentro dos próprios nomes
consultados. Um arquivo vira pedaços em base32, hex ou base64, e cada pedaço vai
como subdomínio de uma zona controlada pelo atacante, por exemplo
`mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com`. O resolvedor da rede repassa a consulta
e o dado sai.

Detectar isso por regras fixas é frágil, e há poucos ataques rotulados para treinar um
classificador. Um **autoencoder** contorna a falta de rótulos: treinado só com
consultas normais, ele aprende a reconstruí-las e erra mais no que foge desse padrão.
O **erro de reconstrução** vira um score de anomalia, que pode alimentar um aviso para
a equipe de suporte ou de segurança.

### Objetivo

Detectar tunelamento DNS pelo erro de reconstrução de autoencoders treinados só com
consultas normais, sem marcar como suspeitos os domínios reais e famosos. O modelo vê
**somente o nome** consultado: IP, cliente, tipo DNS e rótulo não são features. O
score serve para **priorizar análise humana**, não para bloquear.

A pergunta central do trabalho é: **o que um autoencoder considera normal vem da
arquitetura ou dos dados de treino?** A primeira versão, treinada só com um
laboratório sintético, marcava `google.com` como túnel. Para responder, os sistemas
abaixo foram avaliados com o mesmo protocolo, ou seja, os mesmos splits, a mesma
normalização, o mesmo critério de parada e o mesmo tipo de limiar:

1. **CharAE**, autoencoder da sequência de caracteres;
2. **HybridAE**, caracteres e atributos lexicais juntos;
3. **DenseAE**, só os atributos lexicais;
4. **Entropia de Shannon** e **Isolation Forest**, baselines sem rede neural.

Cada autoencoder existe em duas versões com a **mesma arquitetura**: o **v2**,
treinado só com o laboratório, e o **v3**, treinado também com nomes reais.

## 2. Desenvolvimento e técnicas utilizadas

![Pipeline do projeto](doc/figures/pipeline.png)

### 2.1 Dataset

- **Laboratório, dataset-v2.** Um gerador em Docker consulta servidores dnsmasq, BIND9
  e Unbound; os logs dos três são alinhados aos rótulos por servidor, IP e janela de
  tempo. São 20.000 registros com 15% de túneis em sete famílias: `base32`, `hex`,
  `base64`, `mixed`, `low_entropy`, `dictionary` e `short`. As zonas são fictícias,
  em `.test`, e os túneis não têm sufixo fixo que os denuncie. Detalhes em
  [doc/laboratorio.md](doc/laboratorio.md).
- **Nomes reais, dataset-v3.** O vocabulário do laboratório é fechado, com cerca de
  3.200 rótulos únicos. O dataset-v3 acrescenta como normais os 30.000 primeiros nomes
  do ranking [Tranco](https://tranco-list.eu/), lista `JZW4Y` de 24/11/2026. É a lista
  padrão, de **domínios registráveis**, como `google.com` e `bbc.co.uk`.
- **Licença.** Os nomes do Tranco ficam fora do Git por causa das licenças dos
  provedores. O repositório guarda o script que baixa a lista e confere o sha256,
  [`scripts/data/fetch-tranco.sh`](scripts/data/fetch-tranco.sh), o que monta o
  dataset, [`source/real_names.py`](source/real_names.py), e as contagens em
  [`summary.json`](data/processed/v3/summary.json).
- **Memes e JJK**, perfis normais do laboratório, ficam limitados a 5% dos normais do
  treino cada um.

### 2.2 Divisão dos dados

- **Split por marca.** O sha256 da marca decide o conjunto: resto 0 a 5 vai para o
  treino, 6 e 7 para a validação, 8 e 9 para o teste. `google.com` e `google.com.br`
  caem juntos, então o teste só tem marcas **nunca vistas** no treino.
- **Enxertos.** Na validação e no teste, cada túnel do laboratório ganha uma cópia sob
  um domínio real do mesmo conjunto. Assim o TLD não denuncia a classe.
- **Treino só com normais**, como pede o autoencoder; os túneis aparecem só na
  validação e no teste.

<!-- gerado:dados-v3 -->
| Split | Registros | Domínios únicos | Nomes reais | Túneis do laboratório | Túneis sob domínio real |
|---|---:|---:|---:|---:|---:|
| treino | 29.394 | 23.472 | 17.945 | 0 | 0 |
| validação | 11.409 | 10.084 | 5.947 | 1.508 | 1.436 |
| teste | 11.598 | 10.237 | 6.106 | 1.510 | 1.428 |
<!-- /gerado:dados-v3 -->

O conjunto de teste só é usado na avaliação final. O limiar vem da validação.

### 2.3 Pré-processamento

- **Normalização:** minúsculas, sem o ponto final e sem os sufixos do laboratório
  `.test`, `.example` e `.invalid`. Só valem letras, dígitos, ponto, hífen e
  sublinhado.
- **Sequência:** até 64 caracteres, com vocabulário de caracteres, preenchimento e
  símbolo de desconhecido.
- **42 atributos lexicais:** comprimento, entropia, proporção de dígitos, número e
  tamanho dos rótulos, proporção alfanumérica e frequência de cada caractere, em
  [`source/features.py`](source/features.py).
- **Proibidos como feature:** rótulo, família, tipo DNS, seed, IP e cliente. Um
  `assert` no módulo falha se algum deles entrar.
- **Ruído no treino:** 5% dos caracteres são mascarados e os atributos recebem ruído
  gaussiano de desvio 0,01, na linha do autoencoder com ruído de Vincent et al.

### 2.4 Modelos

![Arquiteturas comparadas](doc/figures/architectures.png)

| Modelo | Entrada | O que reconstrói | Score |
|---|---|---|---|
| CharAE | 64 caracteres | a sequência: embedding de 16, quatro convoluções 1D, latente de 16 e decoder convolucional | entropia cruzada média por caractere, padronizada pelos normais da validação |
| HybridAE | caracteres e 42 atributos | os dois ramos, com o encoder de caracteres iniciado pelo CharAE | `z(CE) + λ·z(MSE)`, com λ = 1 |
| DenseAE | 42 atributos | os atributos, com camadas densas de 32 e 16 neurônios até o latente de 16 | erro quadrático médio |
| Entropia | o nome | nada | entropia de Shannon dos caracteres |
| Isolation Forest | 42 atributos | nada | profundidade média de isolamento, treinado nos normais do treino |

Mais detalhes em [doc/arquitetura.md](doc/arquitetura.md).

### 2.5 Treinamento

- **Perda:** entropia cruzada por caractere no CharAE, com peso 0,2 nas posições de
  preenchimento; erro quadrático médio no DenseAE; a soma ponderada no HybridAE.
- **Otimizador:** Adam, taxa de aprendizado 1e-3, *weight decay* 1e-4, lote de 128.
- **Parada:** até 3.000 épocas, com *early stopping* de paciência 200 sobre a perda de
  validação dos normais; o **melhor checkpoint pela validação** é restaurado.
- **Seeds:** CharAE e HybridAE com 42, 43 e 44; DenseAE com 42.
- **Limiar:** **P99 do score dos normais da validação**, gravado no checkpoint. O
  relatório e a página da demonstração usam o mesmo valor.
- **Ambiente:** GPU AMD RX 6600 com ROCm 7.2 e PyTorch 2.15; `--device auto` cai para
  CPU sem GPU.

<!-- gerado:treino-v3 -->
| Sistema | Seed | Parâmetros | Épocas | Melhor época | Early stopping | Limiar P99 | Arquivo |
|---|---:|---:|---:|---:|---|---:|---:|
| CharAE | 42 | 147.273 | 394 | 194 | sim | 2,596 | 1,7 MiB |
| CharAE | 43 | 147.273 | 694 | 494 | sim | 2,762 | 1,7 MiB |
| CharAE | 44 | 147.273 | 490 | 290 | sim | 2,866 | 1,7 MiB |
| HybridAE | 42 | 152.179 | 679 | 479 | sim | 5,913 | 1,8 MiB |
| HybridAE | 43 | 152.179 | 626 | 426 | sim | 6,033 | 1,8 MiB |
| HybridAE | 44 | 152.179 | 665 | 465 | sim | 5,347 | 1,8 MiB |
| DenseAE | 42 | 4.378 | 1438 | 1238 | sim | 4,005 | 0,1 MiB |
<!-- /gerado:treino-v3 -->

### 2.6 Métricas

O teste é avaliado **por domínio único**, para que nomes repetidos não pesem mais. Além
de precisão, recall e ROC-AUC:

- **FPR por subconjunto:** normais do laboratório, nomes reais nunca vistos e o
  top-1000 do Tranco;
- **intervalo de confiança de 95%:** Wilson para proporções, bootstrap de 1.000
  reamostragens para AUC;
- **pAUC até FPR de 1%** e **recall a FPR fixo**, porque um detector útil opera com
  poucos falsos positivos;
- **recall com o limiar calibrado nos nomes reais**, a comparação justa com os
  baselines, que não depende dos normais do laboratório;
- **FPR por forma do nome**, comprimento, dígitos, hífens e punycode, e um teste com
  nomes no formato de infraestrutura real;
- **alertas por 10 mil consultas** quando só 1% ou 0,1% do tráfego é túnel;
- **média e desvio entre seeds** e o **teste de McNemar** pareado entre CharAE e
  HybridAE.

Código em [`source/robustness.py`](source/robustness.py),
[`source/infra_check.py`](source/infra_check.py) e
[`source/report_figures.py`](source/report_figures.py). As tabelas deste README são
geradas dos CSV de [`results/evaluation-v3`](results/evaluation-v3) por
[`source/readme_blocks.py`](source/readme_blocks.py), e um teste falha se divergirem.

## 3. Resultados

### 3.1 Antes e depois: o v2 recusava o mundo real

<!-- gerado:antes-depois -->
| Sistema | FPR nomes reais, v2 | FPR nomes reais, v3 | Recall laboratório, v2 | Recall laboratório, v3 |
|---|---:|---:|---:|---:|
| DenseAE | 56,1% | 1,2% | 44,7% | 11,5% |
| CharAE | 99,9% | 1,3% | 99,2% | 96,8% |
| HybridAE | 99,8% | 1,2% | 98,1% | 76,4% |
<!-- /gerado:antes-depois -->

![Antes e depois](results/evaluation-v3/before-after.png)

O CharAE do v2 tem um gargalo global: o nome inteiro vira um vetor de 16 números e
volta. Treinado com cerca de 3.200 rótulos fictícios, aprendeu moldes de nomes
inteiros, e um nome nunca visto era mal reconstruído do começo ao fim. Era um detector
de **novidade**, não de **aleatoriedade**.

Duas correções foram comparadas numa prévia não versionada, com uma seed: trocar a
arquitetura por um autoencoder mascarado, que prevê cada caractere só pelos vizinhos,
ou trocar os dados. Só com o laboratório, a arquitetura nova continuou recusando mais
de 90% dos nomes reais; a rede antiga com nomes reais no treino resolveu. O v3 mantém
as arquiteturas e troca os dados.

| Domínios famosos | Erro por caractere |
|---|---|
| ![Domínios famosos](results/evaluation-v3/famous-domains.png) | ![Erro por caractere](results/evaluation-v3/character-errors.png) |

### 3.2 Comparação entre os modelos no teste do v3

Teste do dataset-v3 por domínio único, limiar P99, seed 42, intervalo de 95% entre
colchetes:

<!-- gerado:tabela-v3 -->
| Sistema | FPR nomes reais | FPR top-1000 | FPR laboratório | Recall laboratório | Recall sob domínio real | ROC-AUC | pAUC até 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Entropia | 0,1% [0,0%; 0,2%] | 0,0% [0,0%; 1,8%] | 6,4% [5,1%; 7,9%] | 42,0% [39,5%; 44,5%] | 50,6% [48,0%; 53,1%] | 0,8817 | 0,6643 |
| Isolation Forest | 0,5% [0,3%; 0,7%] | 0,5% [0,1%; 2,6%] | 5,8% [4,6%; 7,2%] | 21,5% [19,5%; 23,7%] | 18,7% [16,8%; 20,8%] | 0,8664 | 0,5606 |
| DenseAE | 1,2% [1,0%; 1,5%] | 0,5% [0,1%; 2,6%] | 0,0% [0,0%; 0,3%] | 11,5% [10,0%; 13,2%] | 10,6% [9,1%; 12,3%] | 0,8472 | 0,5364 |
| CharAE | 1,3% [1,1%; 1,6%] | 0,0% [0,0%; 1,8%] | 0,0% [0,0%; 0,3%] | 96,8% [95,7%; 97,5%] | 99,2% [98,5%; 99,5%] | 0,9986 | 0,9606 |
| HybridAE | 1,2% [0,9%; 1,5%] | 0,5% [0,1%; 2,6%] | 0,0% [0,0%; 0,3%] | 76,4% [74,2%; 78,5%] | 86,3% [84,4%; 88,0%] | 0,9939 | 0,8164 |

- **CharAE, 3 seeds:** FPR nomes reais 1,3% ± 0,1%; recall laboratório 97,5% ± 0,6%; recall sob domínio real 99,0% ± 0,2%.
- **HybridAE, 3 seeds:** FPR nomes reais 1,2% ± 0,2%; recall laboratório 76,9% ± 3,7%; recall sob domínio real 83,0% ± 4,9%.
<!-- /gerado:tabela-v3 -->

<!-- gerado:comparacao -->
Na média de 3 seeds, com os números da lista acima: os falsos positivos do CharAE e do HybridAE em nomes reais ficam na mesma faixa, dentro da variação entre seeds, e o CharAE encontra mais túneis. No teste de McNemar pareado, que compara os acertos dos dois no mesmo teste: seed 42, p = 7,87e-95; seed 43, p = 2,54e-144; seed 44, p = 1,04e-92. Em todas as seeds p < 0,05: a diferença nos acertos não se explica por acaso.
<!-- /gerado:comparacao -->

![ROC e PR do v3](results/evaluation-v3/roc-pr-v3.png)

### 3.3 Comparação justa com os baselines

Na tabela acima, cada sistema usa o próprio P99, calculado sobre todos os normais da
validação. A entropia sai prejudicada pelos hashes de CDN do laboratório, que têm
entropia alta e são normais. Para comparar o que importa fora do laboratório, o limiar
de cada sistema foi recalibrado para um FPR alvo **só nos nomes reais** da validação.
Cada célula traz o recall dos túneis do laboratório, o recall dos túneis sob domínio
real e o FPR obtido nos nomes reais do teste:

<!-- gerado:baselines-reais -->
| Sistema | FPR alvo 0,1% | FPR alvo 0,5% | FPR alvo 1% |
|---|---|---|---|
| CharAE | 83,2% / 89,2% · FPR 0,15% | 93,6% / 97,1% · FPR 0,43% | 96,0% / 98,5% · FPR 0,90% |
| HybridAE | 40,4% / 48,0% · FPR 0,16% | 59,4% / 65,8% · FPR 0,39% | 69,2% / 78,5% · FPR 0,80% |
| DenseAE | 4,8% / 3,9% · FPR 0,11% | 8,2% / 7,2% · FPR 0,52% | 10,3% / 9,4% · FPR 0,87% |
| Entropia | 51,8% / 61,0% · FPR 0,16% | 63,9% / 71,7% · FPR 0,38% | 69,1% / 75,6% · FPR 0,69% |
| Isolation Forest | 12,5% / 9,8% · FPR 0,15% | 24,7% / 22,3% · FPR 0,77% | 30,4% / 29,4% · FPR 1,10% |
<!-- /gerado:baselines-reais -->

### 3.4 Recall por família

Recall na zona do laboratório / sob domínio real, seed 42:

<!-- gerado:familias -->
| Família | CharAE | HybridAE | DenseAE | Entropia | Isolation Forest |
|---|---:|---:|---:|---:|---:|
| `base32` | 97,6% / 100,0% | 89,1% / 95,5% | 0,0% / 0,0% | 84,4% / 89,5% | 34,1% / 28,5% |
| `base64` | 100,0% / 99,5% | 79,5% / 91,0% | 1,0% / 1,0% | 74,8% / 78,6% | 11,0% / 11,0% |
| `hex` | 99,5% / 100,0% | 96,8% / 99,4% | 6,5% / 6,4% | 68,1% / 78,5% | 91,2% / 84,9% |
| `mixed` | 94,3% / 100,0% | 65,6% / 88,7% | 0,0% / 0,0% | 50,9% / 71,2% | 4,7% / 6,6% |
| `low_entropy` | 98,1% / 99,1% | 96,7% / 97,2% | 74,1% / 64,8% | 0,0% / 0,5% | 10,4% / 12,2% |
| `dictionary` | 100,0% / 100,0% | 84,5% / 89,8% | 0,0% / 0,0% | 7,7% / 20,9% | 0,0% / 0,0% |
| `short` | 87,4% / 95,8% | 22,3% / 46,0% | 0,0% / 0,0% | 12,1% / 22,3% | 0,5% / 0,5% |
<!-- /gerado:familias -->

![Recall por família](results/evaluation-v3/recall-by-family-charae-v3.png)

### 3.5 Treino, seeds e operação

| Curvas de treino em todas as seeds | Variação entre seeds |
|---|---|
| ![Curvas de treino](results/evaluation-v3/training-v3.png) | ![Variação entre seeds](results/evaluation-v3/seeds.png) |

| Distribuição dos scores | Recall e FPR por limiar |
|---|---|
| ![Distribuição dos scores](results/evaluation-v3/score-distributions-charae-v3.png) | ![Recall e FPR por limiar](results/evaluation-v3/operating-curve-charae-v3.png) |

![Alertas por 10 mil consultas](results/evaluation-v3/alerts-per-10k.png)

### 3.6 Análise crítica

**1. Os dados decidem o que é normal.** Com a mesma arquitetura, o CharAE treinado só
com o laboratório sinalizava quase todos os nomes reais nunca vistos; retreinado com
nomes reais, sinaliza pouco mais de 1% deles e aceita os domínios famosos da lista de
teste, como mostra a tabela da seção 3.1. Nenhuma camada mudou.

**2. Com o limiar calibrado nos nomes reais, só o CharAE fica acima da entropia.** Com
o limiar ajustado para 0,1% de falsos positivos nos nomes reais da validação, a tabela
da seção 3.3 mostra o CharAE com recall bem acima da entropia, e o HybridAE e o DenseAE
abaixo dela. No próprio P99, a entropia parecia bem pior, porque o limiar dela é puxado
para cima pelos hashes de CDN do laboratório. É a comparação com limiar nos nomes reais
que vale fora do laboratório.

**3. A hipótese do híbrido não se confirmou no v3.** No dataset-v2, o HybridAE tinha
metade do FPR do CharAE com recall um pouco menor; veja a [hipótese do
híbrido](roadmap.md#hipótese-do-híbrido). No v3, os 42 atributos lexicais quase não
separam as classes: o DenseAE, que só vê esses atributos, encontra poucos túneis. O
HybridAE, que soma o erro deles ao score, encontra bem menos túneis que o CharAE, com
falsos positivos parecidos em nomes reais. Se a perda vem da soma no score ou do treino
conjunto do encoder **não foi medido**: falta repetir no v3 a ablação de λ. Uma
explicação provável, também não medida, é que comprimento, entropia e frequência de
letras dos nomes reais variam tanto que o erro desses atributos vira ruído.

**4. As famílias que escapam são as que levam pouca informação por nome.** No CharAE,
`short` tem o menor recall: um payload de poucos caracteres se parece com um nome
qualquer. A entropia não enxerga `low_entropy` nem `dictionary`, por construção, e o
DenseAE só pega `low_entropy`, como mostra a tabela da seção 3.4.

**5. "Nome real" no teste é domínio registrável curto.** A lista Tranco usada guarda só
domínios registráveis. No teste, os nomes de três rótulos são, na prática, domínios sob
sufixos de dois níveis como `com.br` e `co.uk`; nome com subdomínio de verdade quase
não aparece. Por forma do nome, o falso positivo cresce com o comprimento, com dígitos,
com hífens e no punycode:

<!-- gerado:estratos -->
| Nomes reais do teste | Nomes | CharAE | HybridAE | Entropia |
|---|---:|---:|---:|---:|
| todos | 6.106 | 1,3% [1,1%; 1,6%] | 1,2% [0,9%; 1,5%] | 0,1% [0,0%; 0,2%] |
| até 14 caracteres | 4.733 | 0,8% [0,5%; 1,1%] | 1,2% [1,0%; 1,6%] | 0,0% [0,0%; 0,1%] |
| 15 a 19 caracteres | 1.128 | 0,9% [0,5%; 1,6%] | 0,4% [0,2%; 1,0%] | 0,0% [0,0%; 0,3%] |
| 20 a 29 caracteres | 240 | 12,5% [8,9%; 17,3%] | 1,7% [0,6%; 4,2%] | 1,2% [0,4%; 3,6%] |
| 30 caracteres ou mais | 5 | 100,0% [56,6%; 100,0%] | 60,0% [23,1%; 88,2%] | 20,0% [3,6%; 62,4%] |
| 3 dígitos ou mais | 85 | 23,5% [15,8%; 33,6%] | 36,5% [27,0%; 47,1%] | 3,5% [1,2%; 9,9%] |
| hífen no primeiro rótulo | 479 | 1,9% [1,0%; 3,5%] | 0,6% [0,2%; 1,8%] | 0,2% [0,0%; 1,2%] |
| 2 hífens ou mais no primeiro rótulo | 41 | 12,2% [5,3%; 25,5%] | 2,4% [0,4%; 12,6%] | 0,0% [0,0%; 8,6%] |
| punycode (`xn--`) | 9 | 88,9% [56,5%; 98,0%] | 66,7% [35,4%; 87,9%] | 22,2% [6,3%; 54,7%] |
| 3 rótulos ou mais | 502 | 1,2% [0,5%; 2,6%] | 0,6% [0,2%; 1,7%] | 0,0% [0,0%; 0,8%] |
<!-- /gerado:estratos -->

Um log de verdade também tem nomes de máquina. Os nomes abaixo foram **montados a partir
de formatos públicos** desses serviços, não capturados de tráfego, e mostram o limite,
não uma taxa:

<!-- gerado:infra -->
| Categoria | Nome | Formato | Score, seed 42 | Seeds que sinalizam |
|---|---|---|---:|---:|
| infraestrutura | `23.11.210.54.in-addr.arpa` | reversa IPv4 fora do laboratório | **3,85** | 3 de 3 |
| infraestrutura | `23.11.210.54.zen.spamhaus.org` | lista de bloqueio por DNS (Spamhaus) | **8,91** | 3 de 3 |
| infraestrutura | `_dmarc.ufrn.br` | política de e-mail DMARC | **3,11** | 2 de 3 |
| infraestrutura | `_ldap._tcp.dc._msdcs.campus.ufrn.br` | SRV do Active Directory | **5,43** | 3 de 3 |
| infraestrutura | `e3528.dscg.akamaiedge.net` | CDN Akamai | **5,28** | 3 de 3 |
| infraestrutura | `rr4---sn-bg0eznek.googlevideo.com` | CDN do YouTube | **4,83** | 3 de 3 |
| infraestrutura | `d3c4a7b9e1f2k8.cloudfront.net` | CDN CloudFront | **4,89** | 3 de 3 |
| infraestrutura | `ec2-54-210-11-23.compute-1.amazonaws.com` | nome público de máquina EC2 | **8,88** | 3 de 3 |
| infraestrutura | `internal-api-prod-1234567890.us-east-1.elb.amazonaws.com` | balanceador ELB da AWS | **16,02** | 3 de 3 |
| infraestrutura | `meu-bucket-logs-2026.s3.sa-east-1.amazonaws.com` | bucket S3 | **11,21** | 3 de 3 |
| infraestrutura | `afd-prod-eus-7f3a9b.azurefd.net` | Azure Front Door | **4,42** | 3 de 3 |
| infraestrutura | `ipv4-c072-for001-ix.1.oca.nflxvideo.net` | servidor de vídeo da Netflix | **6,87** | 3 de 3 |
| infraestrutura | `17-courier.push.apple.com` | push da Apple | **2,60** | 3 de 3 |
| infraestrutura | `mmg.whatsapp.net` | mídia do WhatsApp | 1,45 | 0 de 3 |
| reputação por DNS | `0.0.0.0.1.0.0.4e.13cbtnfnsnodxyzn7aj8yaw8n6.avqs.mcafee.com` | consulta de reputação McAfee GTI | **26,73** | 3 de 3 |
| reputação por DNS | `3a7bd3e2360a3d29eea436fcfb7e44c735d117c4.sxl4.sophosxl.net` | consulta de reputação Sophos | **17,41** | 3 de 3 |
| UFRN | `portal.ufrn.br` | portal | 1,80 | 0 de 3 |
| UFRN | `sigaa.ufrn.br` | SIGAA | 1,75 | 0 de 3 |
| UFRN | `sigeventos.ufrn.br` | eventos | 1,83 | 0 de 3 |
| UFRN | `autenticacao.ufrn.br` | autenticação | 2,42 | 1 de 3 |
| UFRN | `www.ect.ufrn.br` | site da ECT | **2,95** | 2 de 3 |
| UFRN | `ava.imd.ufrn.br` | ambiente virtual do IMD | **2,93** | 1 de 3 |
| serviço popular com subdomínio | `teams.microsoft.com` | Microsoft Teams | 1,30 | 0 de 3 |
| serviço popular com subdomínio | `sso.acesso.gov.br` | login do gov.br | 2,06 | 0 de 3 |
| serviço popular com subdomínio | `www.youtube.com` | YouTube | 0,90 | 0 de 3 |
| serviço popular com subdomínio | `api.github.com` | API do GitHub | 0,55 | 0 de 3 |
| serviço popular com subdomínio | `raw.githubusercontent.com` | arquivos do GitHub | **2,86** | 2 de 3 |
| serviço popular com subdomínio | `cdn.discordapp.com` | CDN do Discord | 0,97 | 0 de 3 |
| serviço popular com subdomínio | `www.mercadolivre.com.br` | Mercado Livre | **2,79** | 3 de 3 |
| serviço popular com subdomínio | `open.spotify.com` | Spotify | 0,84 | 0 de 3 |

Em negrito, acima do limiar P99 da seed 42 (2,596): **19 de 30** nomes; seeds avaliadas: 42, 43, 44.
<!-- /gerado:infra -->

Reversas, registros de serviço, CDNs e nuvem são sinalizados. A reversa é um caso
revelador: o treino tem reversas normais, mas todas da rede 172.30 do laboratório, e o
modelo decorou a rede em vez do formato. As consultas de reputação de antivírus são,
na estrutura, túneis legítimos.

**6. O laboratório avalia a si mesmo.** Os autoencoders do v3 sinalizam no máximo um dos
1.194 normais do laboratório, em qualquer seed, porque treinaram com o mesmo gerador;
esse número não mede generalização. A família `dictionary` chega a 100% no CharAE porque só os túneis do
gerador ligam palavras por hífen; nomes reais com dois hífens ou mais estão entre os
mais sinalizados. E os enxertos copiam os payloads dos túneis do laboratório, então os
dois recalls não são independentes.

**7. A taxa base pesa mais que a arquitetura.** Quando só 0,1% das consultas são
túneis, a maioria dos alertas no P99 é falsa, como mostra a figura de alertas por 10
mil consultas. Por isso o score sozinho não basta: é preciso juntar as suspeitas por
zona ao longo do tempo, que é o que o monitor da demonstração simula sem ter sido
avaliado.

### 3.7 Limitações

- **Seeds e split.** Três seeds para o CharAE e o HybridAE, uma para o DenseAE, e um
  único split por marca.
- **Que nomes reais.** Domínios registráveis do top-30.000 do Tranco, com até 60
  caracteres; a entrada do modelo corta o nome em 64. Túneis reais usam nomes de até
  253 caracteres.
- **Túneis sintéticos.** As sete famílias vêm de um gerador, não de ferramentas reais
  como iodine ou dnscat2.
- **Dependência entre amostras.** Os enxertos repetem os payloads do laboratório, e o
  bootstrap reamostra domínios, não payloads nem marcas; os intervalos ficam otimistas.
- **FPR por nome, não por consulta.** Nomes populares pesam o mesmo que nomes raros, e o
  top-1000 tem poucas centenas de nomes no teste.
- **Atalho residual de TLD.** Um classificador que olha só o TLD ainda separa parte das
  classes: AUC de 0,70 no teste do v3, contra 0,73 no dataset-v2, segundo o
  [`summary.json`](data/processed/v3/summary.json).
- **Fonte dos normais.** O Tranco mede popularidade, não segurança, e pode conter
  domínios maliciosos.
- **Escopo lexical.** O modelo não vê resposta, volume, horário nem cliente, e não prova
  exfiltração.

### 3.8 Conclusão

O que um autoencoder considera normal vem inteiro dos dados de treino: a mesma rede que
recusava `google.com` passou a aceitá-lo quando o treino ganhou nomes reais. Entre os
sistemas avaliados, o **CharAE** foi o que manteve recall alto com poucos falsos
positivos em nomes reais, inclusive com o limiar calibrado neles; o HybridAE não
repetiu no v3 a vantagem que tinha no v2, e a entropia, baseline de uma linha, ficou à
frente dele com 0,1% e 0,5% de falsos positivos nos nomes reais.

O alcance do resultado é limitado pelos dados: o v3 aprendeu o que é um domínio
popular curto, não o que é um nome de máquina. O uso responsável é priorizar análise
humana, com as suspeitas agrupadas por zona, nunca bloquear sozinho.

Como trabalhos futuros: usar a lista da Tranco **com subdomínios**; pontuar só a parte
abaixo do domínio registrável e tratar reversas e registros de serviço por regra;
gerar túneis com ferramentas reais; e avaliar a regra por zona em alertas falsos por
hora. O plano completo está no [roadmap](roadmap.md).

## 4. Como reproduzir

```bash
conda env create -f environment.yml && conda activate sixeyesdns
./scripts/data/fetch-tranco.sh                 # baixa a lista JZW4Y e confere o sha256
python -m source.real_names                    # monta data/processed/v3
SPLITS_DIR=data/processed/v3/splits OUTPUT_DIR=results/v3/lexical-s42 \
  ./scripts/model/train-lexical.sh --epochs 3000 --fresh --seed 42   # idem hybrid e semantic
python -m source.robustness                    # results/evaluation-v3/*.csv
python -m source.report_figures                # figuras do v3
python -m source.readme_blocks                 # tabelas e galeria deste README
python -m source.slides                        # doc/apresentacao.pdf
python -m pytest -q
```

**Pesos.** Os checkpoints do v2 estão em `results/autoencoder-*/model.pt`. Os do v3
ficam fora do Git por enquanto; os pesos do CharAE v3 com a seed 42 estão exportados
para a demonstração em [`web/models/v3.json`](web/models/v3.json). Laboratório e
dataset-v2: [doc/laboratorio.md](doc/laboratorio.md).

### Treino em GPU

`--device auto`, o padrão, usa GPU NVIDIA com CUDA ou AMD com ROCm quando o PyTorch a
enxerga e cai para CPU; `DEVICE=cpu` dá execução determinística. O `torch` do PyPI é a
build CUDA: em GPU AMD, instale a ROCm com
`pip install torch --index-url https://download.pytorch.org/whl/rocm7.2`. Treinos
longos aquecem a GPU: acompanhe a temperatura.

## 5. Demonstração interativa

### 5.1 Página no GitHub Pages

**<https://pessoa736.github.io/SixEyesDNS/>**

Funciona no computador e no celular, sem instalar nada, e nada do que se digita ou
envia sai do navegador. Tem três abas:

- **Testar domínio:** o CharAE v2 e o v3 lado a lado, com o veredito e o erro de cada
  caractere;
- **Monitor ao vivo:** simula o uso pretendido do modelo, ligado a um resolvedor. Um
  dnsmasq fictício gera consultas, o modelo julga cada nome e, quando uma zona junta
  subdomínios suspeitos suficientes numa janela de tempo, um aviso aparece para o
  suporte, com uma fila de alertas e um relatório para baixar. No Chrome e no Edge, a
  aba acompanha o arquivo de log de um resolvedor real da máquina. **A regra que junta
  as suspeitas por zona é da demonstração e não foi avaliada;**
- **Analisar arquivo:** um log do dnsmasq, BIND9 ou Unbound, agrupado por domínio e por
  zona e ordenado pelo score.

Como funciona: [`source/export_web.py`](source/export_web.py) exporta os pesos para
JSON, e [`web/sixeyes.js`](web/sixeyes.js) refaz a inferência em JavaScript puro; um
teste confere que o score da página é igual ao do PyTorch. A pasta `web/` é publicada
na branch `gh-pages` por
[`scripts/demo/publish-pages.sh`](scripts/demo/publish-pages.sh). Detalhes em
[doc/demonstracao.md](doc/demonstracao.md).

![Demonstração estática](doc/figures/demo-web.png)

### 5.2 Interface Gradio local

```bash
./scripts/demo/gradio.sh       # http://127.0.0.1:7860
```

Além do teste de domínio, permite adaptar o modelo a um log **normal** do próprio
ambiente, com *fine-tuning* que separa os domínios, preserva o modelo base e se recusa
a rodar com menos de 50 domínios únicos. O ganho dessa adaptação não foi medido com
teste independente. Protocolo em [doc/fine-tuning.md](doc/fine-tuning.md).

## 6. Estrutura do repositório

```
├── README.md
├── roadmap.md                 # plano, decisões e pendências
├── source/                    # dados, modelos, treino, avaliação, figuras, slides
├── tests/                     # pytest, inclusive paridade Python × JavaScript
├── scripts/                   # dados, treino, avaliação, laboratório e demo
├── docker/                    # laboratório: gerador, dnsmasq, BIND9, Unbound, Kea
├── data/processed/            # dataset-v2 e splits; do v3, só summary.json
├── results/                   # checkpoints e figuras do v2; avaliação do v2 e do v3
├── web/                       # página estática da demonstração
└── doc/                       # figuras, roteiro, apresentação e guias
```

## 7. Segurança e ética

Tráfego do laboratório apenas local, sintético e em `.test`; nenhuma exfiltração real.
Sem credenciais, dados pessoais nem listas de terceiros no Git: o Tranco fica fora.
Logs DNS revelam a navegação das pessoas, por isso a demonstração os lê só no
navegador, e o score não autoriza bloqueio automático.

## 8. Referências

- V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczyński e W. Joosen,
  [*Tranco: A Research-Oriented Top Sites Ranking Hardened Against
  Manipulation*](https://tranco-list.eu/assets/tranco-ndss19.pdf), NDSS 2019; lista
  usada: ID `JZW4Y`, 24/11/2026.
- P. Vincent, H. Larochelle, Y. Bengio e P.-A. Manzagol, *Extracting and Composing
  Robust Features with Denoising Autoencoders*, ICML 2008.
- S. Laine, T. Karras, J. Lehtinen e T. Aila, *High-Quality Self-Supervised Deep Image
  Denoising*, NeurIPS 2019; e A. Krull, T.-O. Buchholz e F. Jug, *Noise2Void: Learning
  Denoising from Single Noisy Images*, CVPR 2019, base da prévia mascarada.
- F. T. Liu, K. M. Ting e Z.-H. Zhou, *Isolation Forest*, IEEE ICDM 2008.
- D. P. Kingma e J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015.
- E. B. Wilson, *Probable Inference, the Law of Succession, and Statistical
  Inference*, Journal of the American Statistical Association 22, 1927.
- Q. McNemar, *Note on the Sampling Error of the Difference Between Correlated
  Proportions or Percentages*, Psychometrika 12, 1947.
- [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/),
  [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/) e
  [Gradio](https://www.gradio.app/); laboratório com
  [Dnsmasq](http://thekelleys.org.uk/dnsmasq/), [BIND9](https://www.isc.org/bind/),
  [Unbound](https://nlnetlabs.nl/projects/unbound/) e [Kea](https://kea.isc.org/).

### Uso de IA

| | 🌱 Início do projeto | 🛠️ Resto do projeto |
|---|---|---|
| **Modelos** | GLM 5.3 Flash e Kimi K3.1 Pro, via NVIDIA NIM<br>Kimi K3, ChatGPT Terra 6 e ChatGPT Sol 6, via GitHub Copilot | Claude Opus 5.5 xhigh, da Anthropic |
| **Papel** | código inicial<br>estrutura de pastas e arquivos<br>laboratório DNS em Docker<br>scripts que geram e tratam o dataset<br>treino dos modelos | melhorias no que já existia<br>página estática da demonstração<br>PDF e apresentação interativa |
| **No Git** | 50 commits co-assinados pelo Copilot, de 5 a 8/11/2026: ambiente Python, BIND9, Unbound e Kea no laboratório, dashboard, gerador multi-servidor, modos lexical e semântico, early stopping, DenseAE e baselines | demo estática e slides gerados dos resultados em 9/12/2026; apresentação interativa em 10/12/2026 |

## Todas as figuras

<!-- gerado:galeria -->
<details>
<summary><strong>Projeto</strong></summary>

**Pipeline: laboratório, nomes reais, treino, avaliação e demo** · `doc/figures/pipeline.png`

![Pipeline: laboratório, nomes reais, treino, avaliação e demo](doc/figures/pipeline.png)

**Arquiteturas: DenseAE, CharAE e HybridAE** · `doc/figures/architectures.png`

![Arquiteturas: DenseAE, CharAE e HybridAE](doc/figures/architectures.png)

**Fluxo de treino e calibração do limiar** · `doc/figures/training.png`

![Fluxo de treino e calibração do limiar](doc/figures/training.png)

**Fluxo da demonstração e da adaptação (fine-tuning)** · `doc/figures/demo.png`

![Fluxo da demonstração e da adaptação (fine-tuning)](doc/figures/demo.png)

**Demo estática no navegador (GitHub Pages)** · `doc/figures/demo-web.png`

![Demo estática no navegador (GitHub Pages)](doc/figures/demo-web.png)

**Fases do projeto** · `doc/figures/roadmap.png`

![Fases do projeto](doc/figures/roadmap.png)

</details>
<details>
<summary><strong>Nomes reais</strong></summary>

**Antes × depois: FPR em nomes reais e recall, v2 × v3, com IC de 95%** · `results/evaluation-v3/before-after.png`

![Antes × depois: FPR em nomes reais e recall, v2 × v3, com IC de 95%](results/evaluation-v3/before-after.png)

**Domínios famosos: score menos limiar, v2 × v3** · `results/evaluation-v3/famous-domains.png`

![Domínios famosos: score menos limiar, v2 × v3](results/evaluation-v3/famous-domains.png)

**Formatos de infraestrutura: score menos limiar do CharAE** · `results/evaluation-v3/infra-check.png`

![Formatos de infraestrutura: score menos limiar do CharAE](results/evaluation-v3/infra-check.png)

**FPR nos nomes reais por forma do nome, com IC de 95%** · `results/evaluation-v3/real-name-strata.png`

![FPR nos nomes reais por forma do nome, com IC de 95%](results/evaluation-v3/real-name-strata.png)

**Erro por caractere, v2 × v3** · `results/evaluation-v3/character-errors.png`

![Erro por caractere, v2 × v3](results/evaluation-v3/character-errors.png)

</details>
<details>
<summary><strong>Resultados</strong></summary>

**ROC com FPR em escala log e precisão × recall** · `results/evaluation-v3/roc-pr-v3.png`

![ROC com FPR em escala log e precisão × recall](results/evaluation-v3/roc-pr-v3.png)

**Distribuição dos scores do CharAE por subconjunto** · `results/evaluation-v3/score-distributions-charae-v3.png`

![Distribuição dos scores do CharAE por subconjunto](results/evaluation-v3/score-distributions-charae-v3.png)

**Recall e FPR em função do limiar** · `results/evaluation-v3/operating-curve-charae-v3.png`

![Recall e FPR em função do limiar](results/evaluation-v3/operating-curve-charae-v3.png)

**Recall por família: laboratório × sob domínio real** · `results/evaluation-v3/recall-by-family-charae-v3.png`

![Recall por família: laboratório × sob domínio real](results/evaluation-v3/recall-by-family-charae-v3.png)

**Alertas por 10 mil consultas em prevalência real** · `results/evaluation-v3/alerts-per-10k.png`

![Alertas por 10 mil consultas em prevalência real](results/evaluation-v3/alerts-per-10k.png)

**Variação entre seeds** · `results/evaluation-v3/seeds.png`

![Variação entre seeds](results/evaluation-v3/seeds.png)

**Curvas de treino do v3 em todas as seeds** · `results/evaluation-v3/training-v3.png`

![Curvas de treino do v3 em todas as seeds](results/evaluation-v3/training-v3.png)

</details>
<details>
<summary><strong>Avaliação padrão</strong></summary>

**Curvas ROC e PR de todos os sistemas (avaliação padrão)** · `results/evaluation/roc-pr.png`

![Curvas ROC e PR de todos os sistemas (avaliação padrão)](results/evaluation/roc-pr.png)

**Matrizes de confusão de todos os sistemas** · `results/evaluation/confusion-matrices.png`

![Matrizes de confusão de todos os sistemas](results/evaluation/confusion-matrices.png)

**Precisão esperada por prevalência** · `results/evaluation/prevalence.png`

![Precisão esperada por prevalência](results/evaluation/prevalence.png)

**FPR por perfil de normal** · `results/evaluation/fpr-by-profile.png`

![FPR por perfil de normal](results/evaluation/fpr-by-profile.png)

**Recall por família de túnel** · `results/evaluation/recall-by-family.png`

![Recall por família de túnel](results/evaluation/recall-by-family.png)

**Família fora da calibração (leave-one-family-out)** · `results/evaluation/lofo.png`

![Família fora da calibração (leave-one-family-out)](results/evaluation/lofo.png)

**Explicabilidade por atributo** · `results/evaluation/explain-attributes.png`

![Explicabilidade por atributo](results/evaluation/explain-attributes.png)

**Explicabilidade por caractere** · `results/evaluation/explain-characters.png`

![Explicabilidade por caractere](results/evaluation/explain-characters.png)

</details>
<details>
<summary><strong>Treino do CharAE</strong></summary>

**CharAE: perdas de treino e validação, com a melhor época** · `results/autoencoder-lexical/losses.png`

![CharAE: perdas de treino e validação, com a melhor época](results/autoencoder-lexical/losses.png)

**CharAE: métricas de validação e teste no limiar P99** · `results/autoencoder-lexical/metrics.png`

![CharAE: métricas de validação e teste no limiar P99](results/autoencoder-lexical/metrics.png)

**CharAE: matrizes de confusão da validação e do teste** · `results/autoencoder-lexical/confusion-matrices.png`

![CharAE: matrizes de confusão da validação e do teste](results/autoencoder-lexical/confusion-matrices.png)

**CharAE: distribuição dos scores com o limiar** · `results/autoencoder-lexical/score-distributions.png`

![CharAE: distribuição dos scores com o limiar](results/autoencoder-lexical/score-distributions.png)

**CharAE: espaço latente projetado em 2D** · `results/autoencoder-lexical/latent-space.png`

![CharAE: espaço latente projetado em 2D](results/autoencoder-lexical/latent-space.png)

**CharAE: exemplos do teste com o erro de reconstrução** · `results/autoencoder-lexical/test-samples.png`

![CharAE: exemplos do teste com o erro de reconstrução](results/autoencoder-lexical/test-samples.png)

**CharAE: mais exemplos do teste** · `results/autoencoder-lexical/test-samples-2.png`

![CharAE: mais exemplos do teste](results/autoencoder-lexical/test-samples-2.png)

</details>
<details>
<summary><strong>Treino do HybridAE</strong></summary>

**HybridAE: perdas de treino e validação, com a melhor época** · `results/autoencoder-hybrid/losses.png`

![HybridAE: perdas de treino e validação, com a melhor época](results/autoencoder-hybrid/losses.png)

**HybridAE: métricas de validação e teste no limiar P99** · `results/autoencoder-hybrid/metrics.png`

![HybridAE: métricas de validação e teste no limiar P99](results/autoencoder-hybrid/metrics.png)

**HybridAE: matrizes de confusão da validação e do teste** · `results/autoencoder-hybrid/confusion-matrices.png`

![HybridAE: matrizes de confusão da validação e do teste](results/autoencoder-hybrid/confusion-matrices.png)

**HybridAE: distribuição dos scores com o limiar** · `results/autoencoder-hybrid/score-distributions.png`

![HybridAE: distribuição dos scores com o limiar](results/autoencoder-hybrid/score-distributions.png)

**HybridAE: espaço latente projetado em 2D** · `results/autoencoder-hybrid/latent-space.png`

![HybridAE: espaço latente projetado em 2D](results/autoencoder-hybrid/latent-space.png)

**HybridAE: exemplos do teste com o erro de reconstrução** · `results/autoencoder-hybrid/test-samples.png`

![HybridAE: exemplos do teste com o erro de reconstrução](results/autoencoder-hybrid/test-samples.png)

**HybridAE: mais exemplos do teste** · `results/autoencoder-hybrid/test-samples-2.png`

![HybridAE: mais exemplos do teste](results/autoencoder-hybrid/test-samples-2.png)

</details>
<details>
<summary><strong>Treino do DenseAE</strong></summary>

**DenseAE: perdas de treino e validação, com a melhor época** · `results/autoencoder-semantic/losses.png`

![DenseAE: perdas de treino e validação, com a melhor época](results/autoencoder-semantic/losses.png)

**DenseAE: métricas de validação e teste no limiar P99** · `results/autoencoder-semantic/metrics.png`

![DenseAE: métricas de validação e teste no limiar P99](results/autoencoder-semantic/metrics.png)

**DenseAE: matrizes de confusão da validação e do teste** · `results/autoencoder-semantic/confusion-matrices.png`

![DenseAE: matrizes de confusão da validação e do teste](results/autoencoder-semantic/confusion-matrices.png)

**DenseAE: distribuição dos scores com o limiar** · `results/autoencoder-semantic/score-distributions.png`

![DenseAE: distribuição dos scores com o limiar](results/autoencoder-semantic/score-distributions.png)

**DenseAE: espaço latente projetado em 2D** · `results/autoencoder-semantic/latent-space.png`

![DenseAE: espaço latente projetado em 2D](results/autoencoder-semantic/latent-space.png)

**DenseAE: exemplos do teste com o erro de reconstrução** · `results/autoencoder-semantic/test-samples.png`

![DenseAE: exemplos do teste com o erro de reconstrução](results/autoencoder-semantic/test-samples.png)

**DenseAE: mais exemplos do teste** · `results/autoencoder-semantic/test-samples-2.png`

![DenseAE: mais exemplos do teste](results/autoencoder-semantic/test-samples-2.png)

</details>
<!-- /gerado:galeria -->

## Licença

MIT; veja [LICENSE](LICENSE).
