# SixEyesDNS

**Detecção de Anomalias em Consultas DNS com Autoencoders para Identificação de
Tunelamento e Exfiltração de Dados**

Davi dos Santos Passos · Aprendizado Profundo 2026.2, Unidade III · categoria
*Autoencoders para Anomalias e Ruído*

**[Demonstração no navegador](https://pessoa736.github.io/SixEyesDNS/)** ·
**[apresentação interativa](https://pessoa736.github.io/SixEyesDNS/apresentacao/)** ·
[apresentação em PDF](doc/apresentacao.pdf) · [roteiro](doc/roteiro-apresentacao.md) ·
[requisitos](doc/info/Descricao_do_Trabalho.md) · [roadmap](roadmap.md)

<!-- gerado:destaque -->
> Os autoencoders de caracteres detectam **99,2%** (CharAE) e **98,1%** (HybridAE)
> dos túneis do teste do dataset-v2, com **1,09%** e **0,55%** de falsos positivos; a
> entropia de Shannon e o Isolation Forest ficam perto de **33%**. Treinado só com o
> laboratório, porém, o CharAE marcava **99,95%** dos nomes reais como suspeitos; numa
> prévia com nomes reais no treino (uma seed), caiu para **0,9%**.
<!-- /gerado:destaque -->

## 1. Introdução

Tunelamento DNS esconde dados em nomes de domínio, em subdomínios longos codificados
em base32, hex ou base64, e aproveita que o DNS quase sempre atravessa o firewall.
Como há poucos ataques rotulados, o projeto aprende como é o tráfego **normal**: um
autoencoder treinado só com consultas normais usa o **erro de reconstrução** como
score de anomalia. O modelo vê somente o **nome** consultado; IP, cliente, rótulo e
tipo DNS não são features. O score serve para **priorizar análise humana**, não
para bloquear.

A primeira versão, treinada só com um laboratório sintético, marcava como suspeito
quase todo domínio real, `google.com` incluído. Este trabalho mostra por que isso
acontecia e como a correção veio dos dados, não da arquitetura.

## 2. Desenvolvimento e técnicas

### 2.1 Dados

![Pipeline do projeto](doc/figures/pipeline.png)

**Laboratório, dataset-v2.** Um gerador consulta dnsmasq, BIND9 e Unbound em
Docker; os logs são alinhados aos rótulos e divididos em treino, validação e teste
sem domínio repetido entre eles. São 20.000 registros com 15% de túneis em sete
famílias, `base32`, `hex`, `base64`, `mixed`, `low_entropy`, `dictionary` e
`short`, sob zonas fictícias e sem sufixo fixo. Detalhes em
[doc/laboratorio.md](doc/laboratorio.md).

**Nomes reais, dataset-v3.** O vocabulário do laboratório é fechado. O dataset-v3
acrescenta como normais os 30.000 primeiros nomes do ranking
[Tranco](https://tranco-list.eu/), lista `JZW4Y` de 24/11/2026, com três cuidados:

- **split por marca:** `google.com` e `google.com.br` caem no mesmo conjunto pelo
  sha256 da etiqueta registrável, então o teste só tem marcas nunca vistas no treino;
- **enxertos:** na validação e no teste, cada túnel do laboratório ganha uma cópia
  sob um domínio real, para que o TLD não denuncie a classe;
- **memes e JJK**, perfis normais do laboratório, limitados a 5% dos normais do
  treino cada.

Os nomes do Tranco ficam fora do Git por causa das licenças: o repositório guarda o
script que baixa a lista e confere o sha256, `scripts/data/fetch-tranco.sh`, o que
monta o dataset, [`source/real_names.py`](source/real_names.py), e as contagens em
[`summary.json`](data/processed/v3/summary.json):

<!-- gerado:dados-v3 -->
| Split | Registros | Domínios únicos | Nomes reais | Túneis do laboratório | Túneis sob domínio real |
|---|---:|---:|---:|---:|---:|
| treino | 29.394 | 23.472 | 17.945 | 0 | 0 |
| validação | 11.409 | 10.084 | 5.947 | 1.508 | 1.436 |
| teste | 11.598 | 10.237 | 6.106 | 1.510 | 1.428 |
<!-- /gerado:dados-v3 -->

### 2.2 Modelos e treino

![Arquiteturas comparadas](doc/figures/architectures.png)

A entrada tem 64 caracteres e 42 atributos lexicais; o espaço latente, 16
dimensões. O **DenseAE** reconstrói os atributos, com score MSE; o **CharAE**
reconstrói a sequência de caracteres, com entropia cruzada; o **HybridAE** combina
os dois, `z(CE) + λ·z(MSE)` com λ = 1. Os baselines sem rede neural são a entropia
de Shannon e o Isolation Forest. O treino usa Adam, só normais, máscara e ruído na
entrada, na linha do autoencoder com ruído de Vincent et al., e early stopping com
paciência de 200 épocas; cada autoencoder do v3 foi treinado com as seeds 42, 43 e
44. O limiar é o **P99 dos normais da validação** e o teste nunca o escolhe. Mais
em [doc/arquitetura.md](doc/arquitetura.md).

### 2.3 Como medir

O teste é avaliado **por domínio único**, para que nomes repetidos não pesem mais.
Além de precisão, recall e ROC-AUC, o relatório mede:

- **FPR por subconjunto:** normais do laboratório, nomes reais nunca vistos e o
  top-1000 do Tranco;
- **intervalo de confiança de 95%:** Wilson para proporções, bootstrap para AUC;
- **pAUC até FPR de 1%** e **recall a FPR fixa**, porque um detector útil opera
  com poucos falsos positivos;
- **alertas por 10 mil consultas** quando só 1% ou 0,1% do tráfego é túnel;
- **média e desvio entre seeds** e o teste de McNemar pareado entre CharAE e
  HybridAE.

Código em [`source/robustness.py`](source/robustness.py) e
[`source/report_figures.py`](source/report_figures.py). Por enquanto, as tabelas de
resultados mostram o dataset-v2, de [`results/evaluation`](results/evaluation), e a
prévia do v3; quando a avaliação do v3 terminar, `results/evaluation-v3` é gerado e
[`source/readme_blocks.py`](source/readme_blocks.py) reescreve as tabelas a partir dos
CSV, e um teste falha se divergirem.

### 2.4 Demonstração

A [página da demonstração](https://pessoa736.github.io/SixEyesDNS/) roda o CharAE
v2 e o v3 lado a lado **no navegador**: os pesos foram exportados para JavaScript
puro por [`source/export_web.py`](source/export_web.py), e um teste confere que o
score da página é igual ao do PyTorch. Ela testa um domínio, mostrando o erro por
caractere, e analisa um log do dnsmasq, BIND9 ou Unbound sem enviá-lo a servidor
algum. A aba **Monitor ao vivo** simula o uso pretendido: um resolvedor fictício
gera consultas, o modelo julga cada nome e, quando uma zona junta subdomínios
suspeitos suficientes numa janela de tempo, um aviso aparece para o suporte, com
uma fila de alertas e um relatório para baixar. No Chrome e no Edge, a mesma aba
acompanha o arquivo de log de um resolvedor real da máquina. A regra que junta as
suspeitas por zona é da demonstração e não foi avaliada. A adaptação a um log normal
do próprio ambiente continua na interface local, `./scripts/demo/gradio.sh`.

![Demonstração estática](doc/figures/demo-web.png)

## 3. Resultados

### 3.1 O primeiro modelo recusava o mundo real

<!-- gerado:antes-depois -->
Nomes reais tratados como normais, limiar P99 da validação de cada modelo
([`external_check.csv`](results/evaluation/external_check.csv)):

| Modelo, treinado só no laboratório | Top-2000 do Tranco marcados | Normais do teste marcados |
|---|---:|---:|
| CharAE v2 | 99,95% | 2,3% |
| HybridAE v2 | 99,9% | 1,2% |
| DenseAE v2 | 60,9% | 1,1% |

Prévia não versionada, uma seed, split por marca (6.113 marcas nunca vistas no
teste); os números do v3 com três seeds substituem esta tabela:

| Sistema | FPR Tranco não visto | FPR top-1000 | Recall laboratório | Recall sob domínio real | Famosos aceitos |
|---|---:|---:|---:|---:|---:|
| CharAE v2, só laboratório | 99,9% | 100% | 0,990 | 1,000 | 0/20 |
| Autoencoder mascarado, só laboratório | 97,8% | 93,4% | 0,950 | 1,000 | 0/20 |
| **CharAE, laboratório + Tranco** | **0,9%** | **0,0%** | **0,949** | **0,987** | **20/20** |
<!-- /gerado:antes-depois -->

O CharAE do v2 tem um gargalo global: o nome inteiro vira um vetor de 16 números e
volta. Treinado com cerca de 3.200 etiquetas fictícias, aprendeu moldes de nomes
inteiros, e um nome nunca visto era mal reconstruído do começo ao fim. Era um
detector de **novidade**, não de **aleatoriedade**. Duas correções foram
comparadas numa prévia não versionada, com uma seed: trocar a arquitetura por um
autoencoder mascarado, que prevê cada caractere só pelos vizinhos, ou trocar os
dados. Só com o laboratório, a arquitetura nova continuou recusando mais de 90% dos
nomes reais; a rede antiga com nomes reais no treino resolveu. O v3 mantém as
arquiteturas e troca os dados.

![Erro por caractere: normais × suspeitas](results/evaluation/explain-characters.png)

### 3.2 Teste

Limiar P99, escolhido nos normais da validação; o teste nunca escolhe limiar.

<!-- gerado:tabela-v3 -->
Enquanto a avaliação do v3 com três seeds não termina, a tabela mostra o teste do
dataset-v2: 4.073 consultas, 37% suspeitas, por registro
([`summary.md`](results/evaluation/summary.md)).

| Sistema | Precisão | Recall | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Entropia de Shannon | 0,917 | 0,338 | 0,494 | 1,79% | 0,761 |
| Isolation Forest | 0,894 | 0,323 | 0,474 | 2,26% | 0,812 |
| DenseAE | 0,981 | 0,448 | 0,615 | 0,51% | 0,949 |
| **CharAE** | 0,982 | **0,992** | **0,987** | 1,09% | **0,9997** |
| **HybridAE** | **0,991** | 0,981 | 0,986 | **0,55%** | 0,9993 |
<!-- /gerado:tabela-v3 -->

![ROC e PR](results/evaluation/roc-pr.png)

Os autoencoders de caracteres superam com folga os baselines: com o mesmo tipo de
limiar, a entropia e o Isolation Forest deixam passar cerca de metade dos túneis ou
mais.
O DenseAE, que só vê 42 atributos, perde os túneis que têm estatísticas parecidas
com as de um nome normal.
<!-- completar quando a fila terminar: CharAE x HybridAE nas seeds e McNemar -->

### 3.3 Operação

![Distribuição dos scores do CharAE](results/autoencoder-lexical/score-distributions.png)

O teste tem 37% de suspeitas, mas em tráfego real túneis são raros. Com o mesmo
recall e FPR, a precisão esperada do HybridAE cai para **64%** quando 1% das
consultas é túnel e para **15%** com 0,1%: a maioria dos alertas seria falsa, e por
isso o score serve para priorizar análise humana
([`prevalence.csv`](results/evaluation/prevalence.csv)).

![Precisão esperada por prevalência](results/evaluation/prevalence.png)

## 4. Análise crítica

- **Túneis curtos escapam.** Famílias que levam poucos caracteres por consulta,
  como `short`, ficam abaixo das demais; o nome isolado não carrega informação
  suficiente.
  ![Recall por família](results/evaluation/recall-by-family.png)
- **Nomes reais ainda sinalizados.** Os falsos positivos em nomes do Tranco são
  sobretudo punycode `xn--`, rótulos longos de palavras coladas e nomes com cara de
  hash, que de fato se parecem com payloads.
- **Atalho residual de TLD.** Um classificador que olha só o TLD ainda separa parte
  das classes: AUC de 0,70 no teste do v3, contra 0,73 no dataset-v2, segundo o
  [`summary.json`](data/processed/v3/summary.json).
- **Dados sintéticos.** Os túneis vêm de um gerador; o Tranco mede popularidade,
  não segurança, e pode conter domínios maliciosos.
- **Adaptação.** Um log contaminado ensinaria o modelo a reconstruir o túnel.
- **Escopo lexical.** O modelo não vê resposta, volume nem tempo, e não prova
  exfiltração.

## 5. Conclusões

1. O que o autoencoder considera normal vem inteiro dos dados de treino: a mesma
   rede que recusava `google.com` passa a aceitá-lo quando o treino contém nomes
   reais.
2. CharAE e HybridAE superam os baselines; limiar e prevalência pesam tanto quanto a
   arquitetura. Ver a [hipótese do híbrido](roadmap.md#hipótese-do-híbrido).
3. Uso responsável: priorizar análise humana, não bloquear. O próximo passo é
   agregar as consultas por zona ao longo do tempo, que é onde os túneis curtos
   aparecem. Mais em [aplicações e limites](doc/aplicacoes.md).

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

## Como reproduzir

```bash
conda env create -f environment.yml && conda activate sixeyesdns
./scripts/data/fetch-tranco.sh                 # baixa a lista JZW4Y e confere o sha256
python -m source.real_names                    # monta data/processed/v3
SPLITS_DIR=data/processed/v3/splits OUTPUT_DIR=results/v3/lexical-s42 \
  ./scripts/model/train-lexical.sh --fresh --seed 42   # idem hybrid e semantic
python -m source.robustness                    # results/evaluation-v3/*.csv
python -m source.report_figures                # figuras do v3
python -m source.slides                        # doc/apresentacao.pdf
python -m source.readme_blocks                 # tabelas e galeria deste README
python -m pytest -q
```

Laboratório e dataset-v2: [doc/laboratorio.md](doc/laboratorio.md). Demonstração:
[doc/demonstracao.md](doc/demonstracao.md).

### Treino em GPU

`--device auto`, o padrão, usa GPU NVIDIA com CUDA ou AMD com ROCm quando o PyTorch
a enxerga e cai para CPU; `DEVICE=cpu` dá execução determinística. O `torch` do PyPI
é a build CUDA: em GPU AMD instale a ROCm com
`pip install torch --index-url https://download.pytorch.org/whl/rocm7.2`. Treinos
longos aquecem a GPU: acompanhe a temperatura.

## Segurança e ética

Tráfego do laboratório apenas local, sintético e `.test`; nenhuma exfiltração real.
Sem credenciais, dados pessoais nem listas de terceiros no Git: o Tranco fica fora.
Logs DNS são sensíveis, por isso a demonstração os lê só no navegador, e o score
não autoriza bloqueio automático.

## Uso de IA

O projeto foi feito com auxílio de modelos de IA. No início do projeto, foram usados
GLM 5.3 Flash e Kimi K3.1 Pro, via NVIDIA NIM, e Kimi K3, ChatGPT Terra 6 e ChatGPT
Sol 6, via GitHub Copilot. Todo o resto foi feito com Claude Opus 5.5 xhigh, da
Anthropic.

## Referências

- V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczyński e W. Joosen,
  [*Tranco: A Research-Oriented Top Sites Ranking Hardened Against
  Manipulation*](https://tranco-list.eu/assets/tranco-ndss19.pdf), NDSS 2019;
  lista usada: ID `JZW4Y`, 24/11/2026.
- P. Vincent, H. Larochelle, Y. Bengio e P.-A. Manzagol, *Extracting and Composing
  Robust Features with Denoising Autoencoders*, ICML 2008.
- S. Laine, T. Karras, J. Lehtinen e T. Aila, *High-Quality Self-Supervised Deep
  Image Denoising*, NeurIPS 2019; e A. Krull, T.-O. Buchholz e F. Jug,
  *Noise2Void: Learning Denoising from Single Noisy Images*, CVPR 2019, base da
  prévia mascarada.
- E. B. Wilson, *Probable Inference, the Law of Succession, and Statistical
  Inference*, Journal of the American Statistical Association 22, 1927.
- [PyTorch](https://pytorch.org/), [scikit-learn](https://scikit-learn.org/),
  [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/) e
  [Gradio](https://www.gradio.app/); laboratório com
  [Dnsmasq](http://thekelleys.org.uk/dnsmasq/), [BIND9](https://www.isc.org/bind/),
  [Unbound](https://nlnetlabs.nl/projects/unbound/) e [Kea](https://kea.isc.org/).
