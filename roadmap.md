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

Atualizado em 09/12/2026, 23h50. A `master` tem o v3 desde o merge da PR #3 pelo
autor (`89fab27`): dataset-v3 com nomes reais do Tranco, avaliação por
subconjunto com intervalos de confiança e baselines, figuras novas, README
reescrito com blocos gerados, slides gerados, roteiro de 8 slides e demo
estática com monitor ao vivo. A demo responde em
<https://pessoa736.github.io/SixEyesDNS/>, servida da branch `gh-pages` (decisão
3). O trabalho segue na branch `v3-fechamento`.

O que falta para a entrega:

- o README novo, no formato de trabalho da disciplina e com todos os números do
  v3, está na branch `v3-fechamento` (PR #4); na `master`, os blocos gerados
  seguem vazios até o merge;
- o `doc/apresentacao.pdf` da `master` ainda é o de 03/12 (bloco 6);
- a suíte da `master` tem 1 falha que depende da ordem dos testes; na
  `v3-fechamento`, corrigida, passam os 315 testes (09/12, 23h50);
- a [análise crítica do v3](#análise-crítica-do-v3-09122026) achou limites que
  precisam entrar no texto, nas figuras e no roteiro antes da apresentação
  (blocos 2, 3, 5 e 6).

![Fases do projeto](doc/figures/roadmap.png)

| Fase | Estado | O que falta |
|---|---|---|
| 1 — Estrutura e schema | concluída | — |
| 2 — Dados | dataset-v2 versionado; dataset-v3 montado, fora do Git, com `summary.json` versionado | v4 com subdomínios (bloco 8) |
| 3 — Modelos, treino e avaliação | v2 e v3 concluídas: sete checkpoints do v3, avaliação final versionada | ablação de λ no v3 (bloco 8) |
| 4 — Demonstração | página estática com monitor ao vivo no Pages; Gradio local | regra de alerta não avaliada (bloco 8) |
| 5 — Relatório e apresentação | README final na PR #4; slides e roteiro sem os números finais | blocos 3, 6 e 7 |
| 6 — Robustez | três seeds do v3 e análise crítica medida | bloco 8 |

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
- sessões automáticas a cada 5 horas (o intervalo de reset do limite de uso)
  verificam o que foi feito e continuam o trabalho começado no chat; a `master`
  e o site só mudam com o merge do autor.
- do kanban do autor: memes e JJK limitados a 5% do treino.
- uma função pretendida do modelo é ficar ligado a um DNS, lendo o log e
  avisando o suporte; a demo estática simula isso (monitor ao vivo).

**09/12/2026, noite:**

- o autor fez o merge da PR #3 (`v3-nomes-reais`) na `master`;
- pediu uma análise crítica do projeto, centrada em problemas e no que poderia
  mudar, e que tudo dela entrasse neste roadmap: seção [Análise crítica do
  v3](#análise-crítica-do-v3-09122026), itens nos blocos 0 a 8 e decisões 8 a
  11.
- o README foi refeito tomando como base o de um colega da mesma disciplina
  (<https://github.com/Ursineblock/Projeto-deep-learning>): cabeçalho com
  disciplina, categoria, autor e matrícula; seções numeradas; tabelas por modelo
  e por família; análise crítica em pontos; limitações; conclusão; reprodução;
  demonstração; estrutura do repositório.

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

### Análise crítica do v3 (09/12/2026)

Medições com o CharAE v3 seed 42 e o limiar do checkpoint (2,596). Primeiro em
prévia não versionada; desde `ba0bad7`, os estratos, o `infra_check` e a
comparação com limiar nos nomes reais estão em `results/evaluation-v3/` e no
README, com as três seeds. A tabela abaixo já usa os números versionados. Scripts em `~/.hermes/sixeyes-v3/analise/`. As
seeds 43 e 44 podem mudar os números; cada item abaixo diz em que bloco a
medição vira módulo versionado.

**1. "Nome real" no v3 é domínio registrável curto.** A lista Tranco usada
guarda só domínios pagáveis: dos 6.106 nomes reais do teste, 5.604 têm 2
rótulos, 500 têm 3 (todos domínios registráveis sob sufixos de dois níveis, como
`co.uk`, `com.br` e `go.jp`) e 2 têm 4. Nome com subdomínio de verdade
praticamente não existe no teste, então o número de rótulos não mostra efeito
(1,34% com 2 rótulos, 1,2% com 3). O falso positivo cresce com o tamanho e com a
cara de nome de máquina:

| Nomes reais do teste | Nomes | FPR |
|---|---:|---:|
| todos | 6.106 | 1,3% |
| 20 a 29 caracteres | 240 | 12,5% |
| mais de 30 caracteres | 5 | 5 de 5 |
| 3 ou mais dígitos | 85 | 23,5% |
| hífen no primeiro rótulo, fora do punycode | 479 | 1,9% |
| 2 ou mais hífens no primeiro rótulo, fora do punycode | 41 | 12,2% |
| punycode (`xn--`) | 9 | 8 de 9 |

**2. Formatos de infraestrutura real são sinalizados.** Dezoito nomes montados a
partir de formatos públicos, não capturados de tráfego: 15 sinalizados. Reversa
`in-addr.arpa` fora da rede do laboratório, lista de bloqueio da Spamhaus,
`_dmarc.ufrn.br`, SRV do Active Directory, Akamai, CloudFront,
`googlevideo.com`, EC2, ELB e S3 da AWS, Azure Front Door, Netflix, McAfee e
Sophos; o push da Apple ficou em 2,60. Passaram WhatsApp, Teams e
`sso.acesso.gov.br`. Os 464 PTR normais do treino são todos da rede 172.30 do
laboratório: o modelo decorou a rede, não o formato. McAfee e Sophos fazem
consultas de reputação codificadas no nome, ou seja, são túneis legítimos na
estrutura.

**3. Risco na demonstração.** `www.ect.ufrn.br` (2,95), `ava.imd.ufrn.br`
(2,93), `raw.githubusercontent.com` (2,86) e `www.mercadolivre.com.br` (2,79)
dão suspeita. `sigaa`, `portal`, `sigeventos` e `autenticacao.ufrn.br`,
`www.youtube.com`, `github.com` e `nubank.com.br` passam.

**4. O laboratório avalia a si mesmo.** FPR 0 em todos os perfis normais do
laboratório, inclusive `normal_hard`, porque o modelo treinou com o mesmo
gerador. A família `dictionary` tem recall 1,000 porque só as suspeitas ligam de
3 a 6 palavras por hífen (`traffic_profiles.py`); é o atalho do item 1 visto do
outro lado. As sete famílias vêm do gerador Python, não de ferramentas reais. Os
enxertos copiam os payloads das suspeitas do laboratório com a zona trocada:
cada payload aparece duas vezes no teste, os recalls do laboratório e dos
enxertos não são independentes e o bootstrap por domínio fica otimista. Recall
por família: `short` 0,874, `mixed` 0,943, as demais de 0,976 a 1,000.

**5. Da métrica por nome ao alerta.** O FPR é contado por nome único; não há
medida ponderada pela popularidade, e o top-1000 tem só 214 nomes no teste (IC
até 1,8%). Com 0,1% de consultas maliciosas, a precisão esperada no limiar atual
é 8,1% (`robustness.csv`). A regra por zona do monitor, que é o que tornaria o
sinal usável pelo suporte, não foi avaliada.

**6. Engenharia.** O nome é cortado em 64 caracteres e o Tranco foi filtrado até
60: o treino não tem nome longo legítimo, e túneis reais usam até 253. O
`model.pt` do v3 está fora do Git, mas os mesmos pesos estão públicos em
`web/models/v3.json`. Há duas pipelines de avaliação (`evaluate.py` do v2, 1.187
linhas, e `robustness.py` do v3) e os artefatos do v2 seguem na raiz. Não há CI.
No navegador, cada nome novo custa cerca de 13 ms. `source/report_figures.py`
muda o estilo global do Matplotlib ao ser importado, o que quebra um teste do v2
(bloco 0).

**O que se sustenta.** Com o limiar de cada sistema calibrado para o mesmo FPR
nos nomes reais da validação, o CharAE ganha da entropia com folga, sem depender
dos normais do laboratório. Hoje cada sistema é comparado no próprio P99, e a
entropia sofre com o `normal_hard` do laboratório (FPR 11,2% nele).

| FPR alvo nos nomes reais | CharAE: recall lab / enxerto | Entropia: recall lab / enxerto |
|---|---|---|
| 0,1% | 0,832 / 0,892 | 0,518 / 0,610 |
| 0,5% | 0,936 / 0,971 | 0,639 / 0,717 |
| 1% | 0,960 / 0,985 | 0,691 / 0,756 |

Itens: blocos 0, 2, 3, 5 e 6 antes da apresentação, marcados **antes da
entrega**; bloco 8 depois. Decisões 8 a 11.

### Decisões pendentes do autor

Responder por número. Sem resposta, as sessões automáticas seguem o padrão.

1. Adotar como v3 o CharAE e o HybridAE do v2 **retreinados com nomes reais**
   se o go/no-go do bloco 1 passar, com o BlindSpotAE só como comparação
   opcional. **Padrão: sim.**
2. Manter os nomes do Tranco fora do Git (versionar só contagens, ID da lista,
   sha256 e o script que baixa). **Padrão: sim.**
3. GitHub Pages. **Situação (09/12):** ativo, servindo a branch `gh-pages`,
   publicada por `./scripts/demo/publish-pages.sh origin/master`. O token do
   `gh` não tem o escopo `workflow`, e o GitHub recusa qualquer push que crie
   arquivo em `.github/workflows` sem ele. Trocar para a origem GitHub Actions
   exige `gh auth refresh -h github.com -s workflow` pelo autor. **Padrão:
   manter a `gh-pages` até a apresentação.**
4. "Memes e JJK em 5% do treino": cada perfil limitado a 5% dos normais do
   treino, ou os dois somados. **Padrão: cada um.**
5. Uma lista de nomes conhecidos (*allowlist*) na demo. **Padrão: não**; o
   veredito vem só do modelo, e o rank do Tranco aparece como informação.
6. Apagar `oryx-build-commands.txt`. **Padrão: manter** até resposta.
7. Site pessoal: PR #6 aberta
   (<https://github.com/pessoa736/pessoa736.github.io/pull/6>), merge pelo
   autor. **Padrão: sim**, sem merge automático.
8. Fazer antes da apresentação, sem retreinar, os itens marcados **antes da
   entrega** nos blocos 0, 2, 3, 5 e 6. **Padrão: sim** (cerca de 2 horas de
   CPU, sem GPU).
9. Demonstração: manter os exemplos e usar `www.ect.ufrn.br` de propósito para
   mostrar o limite, em vez de trocar exemplos e evitar o tema. **Padrão: usar
   de propósito.**
10. Versionar `results/v3/lexical-s42/model.pt`, já que os mesmos pesos estão
    públicos em `web/models/v3.json`. **Padrão: não**, até resposta.
11. Fazer o v4 (normais com subdomínios e o resto do bloco 8) só depois de
    15/12. **Padrão: sim.**

## Pendências em ordem de execução

Todos os itens em aberto estão aqui, uma vez só. Ao concluir um item, mova-o
para a fase de origem em [Histórico por fase](#histórico-por-fase). As sessões
automáticas pegam o primeiro item aberto cujo bloco não dependa do autor.

**Ponto de corte:** se o bloco 1 não confirmar o v3 até **sábado 12/12, 23h59**,
o v2 segue como modelo principal e os blocos 3 a 6 são feitos sobre ele, com o
v3 citado só como próximo passo.

### 0. Consertar a `master`

- [ ] Apagar `oryx-build-commands.txt` (artefato do Codespaces) se o autor
      confirmar que não usa (decisão 6).

### 1. Dataset-v3 e modelo v3 (GPU)

- [ ] Opcional, só depois da fila acima: `BlindSpotAE` em `source/models.py`
      (modo `masked`, arquitetura `blind-spot-v1`; código da prévia em
      `~/.hermes/sixeyes-v3/proto_v3.py`): pilhas causais dilatadas feitas como
      deslocamento + `Linear` (a `nn.Conv1d` dilatada levou 17 s/época na
      prévia, com a GPU dividida, contra 1 s/época sozinha da versão com
      `Linear`; comparação não controlada), teste da propriedade *blind spot* e
      score em bits, para fechar o 2×2 arquitetura × dados com o pipeline do
      repositório.

### 2. Avaliação e métricas (CPU)

- [ ] `source/external_check.py` com o v3: o top-2000 do Tranco mistura marcas
      do treino do v3 (split por marca), então só vale restrito às marcas do
      teste. Decidir se o `robustness.py` e o `infra_check.py` o substituem.

### 3. Gráficos refeitos

- [ ] **Antes da entrega.** Figura do FPR nos nomes reais por forma do nome
      (estratos do bloco 2) e figura do `infra_check` (score de cada formato
      contra o limiar), registradas em `source/figure_index.py`.
- [ ] `doc/figuras.md` gerado a partir de `source/figure_index.py`: cada figura
      com legenda e o CSV de onde vêm os números.
- [ ] Figuras do plano que ficaram fora do `report_figures.py`: espaço latente,
      matrizes de confusão do v3, LOFO e ablação da agregação do score. **Depois
      da entrega**, se couber.

### 4. Demonstração estática (GitHub Pages)

Nada em aberto antes da entrega: a seed 42 exportada é representativa das três.

### 5. README (o trabalho escrito)

Nada em aberto: o README final está na PR #4; a `master` muda com o merge.

### 6. Apresentação (≤ 10 minutos)

- [ ] Gerar `doc/apresentacao.pdf` com os números finais (`python -m
      source.slides`), revisar página a página e versionar. Antes, levar para o
      `compare()` dos slides a regra do README: diferença de FPR menor que o
      desvio entre seeds é a mesma faixa, não uma troca. Hoje o slide diria que
      o HybridAE erra menos em nomes reais, com 1,2% contra 1,3%. Os slides
      também precisam contar o resultado do híbrido no v3.
- [ ] **Antes da entrega.** Slide 8, de limites: a população do FPR e um exemplo
      de formato de infraestrutura sinalizado. No roteiro: a resposta para
      `www.ect.ufrn.br` (decisão 9) e as perguntas "funciona numa rede de
      verdade?" e "por que o laboratório tem FPR 0?".

### 7. Entrega

- [ ] PR `v3-fechamento` → `master` com os blocos 0, 2, 3, 5 e 6; o merge é do
      autor, até **segunda 14/12, 22h** (o professor lê a `master` em 15/12).
- [ ] Conferir a planilha da turma: a linha de 24/11/2026 traz o título
      aprovado, a categoria, o link e o status "Aprovado", com uma célula vazia
      entre "Outro" e o link.
- [ ] Sugerir, sem executar, os comandos `gh repo edit` e a criação da tag
      `entrega-u3` no dia da entrega.
- [ ] Site pessoal: merge da PR #6 pelo autor
      (<https://github.com/pessoa736/pessoa736.github.io/pull/6>) e conferir
      `/projetos/SixEyesDNS/` no ar depois do deploy.
- [ ] Guia resumido da apresentação formal (docx com as regras de formatação do
      autor) na pasta do Drive "UFRN 2026.2 – entregas": versão 1 depois do
      bloco 6, versão final na segunda 14/12.

### 8. Robustez (depois da entrega)

- [ ] Passar `weights_only=True` explícito nos `torch.load`
      (`source/scoring.py`, `source/train.py`) e padronizar os imports de
      `scoring.py` com `finetune.py`.
- [ ] Configurar CI no GitHub Actions para a suíte. Exige o escopo `workflow` no
      token do `gh` (`gh auth refresh -h github.com -s workflow`, pelo autor).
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
- [ ] Serviço de alerta ao lado do resolvedor (`source/monitor.py`): acompanha o
      log como o monitor da demo, usa o mesmo modelo e a mesma regra por zona e
      manda o aviso para um canal do suporte (webhook do Discord ou do Slack, ou
      e-mail). Antes, avaliar a regra de agregação em log longo do laboratório,
      com túneis de ferramentas reais: alertas falsos por hora e atraso até o
      alerta, porque hoje ela não é medida e a precisão por nome é de 8,1% a
      0,1% de prevalência. A inferência do serviço fica em Python ou ONNX com
      cache por nome; no navegador, cada nome novo custa cerca de 13 ms.
      Substitui o antigo item do modo ao vivo para log do dnsmasq.
- [ ] **v4: normais com subdomínios.** Trocar a fonte de nomes reais pela lista
      diária da Tranco **com subdomínios**
      (<https://tranco-list.eu/api/lists/date/latest?subdomains=true>, pública e
      sem conta; mesma origem e mesmo regime de licença do v3), mantendo o split
      por marca pelo domínio registrável. Risco: subdomínios gerados por
      máquina, de CDN e nuvem, entram como normais e podem ensinar o modelo a
      aceitar hash, o que derruba o recall de `hex` e `mixed`; medir as duas
      coisas juntas. Em aberto: proporção entre domínios registráveis e nomes
      com subdomínio, e o tamanho máximo.
- [ ] **Score abaixo do domínio registrável e regras antes do modelo.** Separar
      o nome em domínio registrável (Public Suffix List) e o resto, pontuar o
      resto e usar a zona como contexto. Regras fixas para reversas
      (`in-addr.arpa`, `ip6.arpa`), rótulos com sublinhado (`_dmarc`, SRV),
      listas de bloqueio por DNS e reputação por DNS de antivírus. Risco: a
      lista de permissão vira ponto cego para um túnel sob zona permitida;
      decidir junto com a decisão 5.
- [ ] **Nomes longos.** O nome é cortado em 64 caracteres e o Tranco foi
      filtrado até 60. Medir o recall com payloads de 100 a 253 caracteres e
      testar `max_length` 128 ou score por rótulo.
- [ ] **Reversas do laboratório.** Os 464 PTR normais do treino são todos da
      rede 172.30: gerar reversas de outras redes, ou tratá-las pela regra
      acima.
- [ ] **Túneis de ferramentas reais.** Gerar tráfego de iodine, dnscat2 e
      dns2tcp no laboratório Docker e medir o recall por ferramenta; avaliar
      também um conjunto público rotulado de exfiltração por DNS (a confirmar,
      por exemplo o CIC-Bell-DNS-EXF-2021). Refazer a família `dictionary` sem o
      padrão de palavras ligadas por hífen que só as suspeitas têm, para ela
      deixar de ser trivial.
- [ ] **Enxertos independentes e IC agrupado.** Enxertar payloads novos, não
      cópias das suspeitas do laboratório, e fazer o bootstrap por marca e por
      payload, não por domínio.
- [ ] **FPR por consulta.** Ponderar o FPR dos nomes reais pela popularidade
      (peso pelo rank do Tranco) para estimar alertas falsos por consulta, que é
      o que o suporte sente, e ampliar o top-1000 no teste, hoje com 214 nomes.
- [ ] **Limpeza da `master`.** Mover dataset e resultados do v2 para
      `results/archive/` e `data/processed/archive/`; uma pipeline de avaliação
      só, com o `robustness.py` absorvendo o que falta do `evaluate.py`; decidir
      o `model.pt` do v3 (decisão 10).
- [ ] Metadados de auditoria do dataset-v3 em arquivo separado das features
      (resto do item do dataset-v3): hoje ficam na mesma linha, e só o assert de
      `FEATURE_COLUMNS` impede o uso.
- [ ] **Ablação de λ no v3.** Retreinar o HybridAE com λ = 0, 0,25 e 4 nas três
      seeds para separar o efeito da soma no score do efeito do treino conjunto
      do encoder: no v3 o HybridAE perdeu cerca de 20 pontos de recall para o
      CharAE com FPR na mesma faixa (ver [Hipótese do
      híbrido](#hipótese-do-híbrido)).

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

**Resultado no dataset-v3** (09/12/2026, três seeds, todas com early stopping;
números em `results/evaluation-v3/`): a vantagem do v2 não se repetiu. No
próprio P99, o HybridAE encontra 76,9% ± 3,7% dos túneis do laboratório contra
97,5% ± 0,6% do CharAE, com FPR em nomes reais na mesma faixa, 1,2% ± 0,2%
contra 1,3% ± 0,1%; o McNemar pareado dá p < 1e-90 nas três seeds. Com o limiar
calibrado para 0,1% de FPR nos nomes reais, o HybridAE fica abaixo até da
entropia. O DenseAE, que só vê os 42 atributos, encontra 11,5% dos túneis no
próprio P99: com nomes reais no normal, os atributos quase não separam as
classes. Se a perda do HybridAE vem da soma do erro numérico no score ou do
treino conjunto, só a ablação de λ no v3 (bloco 8) dirá.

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
- [ ] A `master` contém o README com as cinco partes **e os números da avaliação
      final do v3**, e a demonstração estática responde no GitHub Pages (a demo
      responde desde 09/12).
- [ ] `pytest` passa na `master`. Em 09/12, 22h: 309 passam, 1 falha de ordem
      (bloco 0), 1 pulado.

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
- [x] Dataset-v3 sem Docker (`fc6221a`, 09/12/2026): `source/real_names.py` e
      `scripts/data/fetch-tranco.sh` baixam a lista `JZW4Y` (top 100.000,
      pública por ID), conferem o sha256 e montam o dataset a partir do v2
      versionado com nomes do Tranco como normais (ranks 1 a 30.000), split por
      marca (`sha256(marca) % 10`), `normal_meme` e `normal_jjk` limitados a 5%
      dos normais cada, suspeitas enxertadas sob domínios reais na validação e
      no teste e `tld_only_auc` no `summary.json` (0,6957 do v3 contra 0,7313 da
      base). Treino: 29.394 linhas, 17.945 nomes reais; teste: 11.598 linhas,
      6.106 reais, 1.428 enxertos. Só o `summary.json` é versionado.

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
- [x] Avaliação do v3 por subconjunto (`source/robustness.py`; `15e316a`,
      `b70436c`, `523f0f0`): normais do laboratório, Tranco não visto, top-1000,
      suspeitas do laboratório e enxertos; Wilson nas proporções, bootstrap de
      1.000 reamostragens por domínio nas AUCs, pAUC até 1%, recall a FPR de
      0,1% e 1%, alertas por 10 mil consultas e precisão esperada por
      prevalência, média e desvio entre seeds, McNemar CharAE × HybridAE,
      famosos, e entropia e Isolation Forest calibrados como os autoencoders.
      Usa o limiar gravado no checkpoint, o mesmo da demo. Substitui o antigo
      item de estender o `evaluate.py`.
- [x] Fila do v3, seed 42 (09/12/2026, status 0 nos três): lexical-s42 com early
      stopping na época 394, hybrid-s42 e semantic-s42. Scripts de treino
      respeitam `SPLITS_DIR` (`7ce1650`).
- [x] Fila do v3 completa (09/12/2026, 19h16 a 23h39, status 0 em todos): CharAE
      e HybridAE com as seeds 42, 43 e 44 e DenseAE com a 42, todos parados por
      early stopping (`results/evaluation-v3/training.csv`). A fila morreu às
      20h38 com o shell da sessão e foi relançada como unidade do systemd do
      usuário.
- [x] **Go/no-go do v3** (09/12/2026, média das três seeds, P99): o **CharAE
      passa**, com FPR 1,3% em marcas do Tranco nunca vistas, recall 0,990 nos
      enxertos e 0,975 no laboratório. O **HybridAE não passa**: recall 0,830
      nos enxertos e 0,769 no laboratório, abaixo de 0,95 e 0,80. Pelo padrão da
      decisão 1, o v3 adotado é o CharAE; o HybridAE e o DenseAE do v3 ficam
      como comparação.
- [x] Avaliação final do v3 versionada (`ba0bad7`): robustness, seeds, mcnemar,
      famous, training e infra_check em `results/evaluation-v3/`.
- [x] Medidas novas no `robustness.py` (`bcf2f69`): recall por família no
      laboratório e no enxerto; FPR nos nomes reais por forma do nome, com hífen
      contado fora do punycode; recall com o limiar calibrado para 0,1%, 0,5% e
      1% de FPR só nos nomes reais da validação; e `source/infra_check.py`, com
      30 nomes montados de formatos públicos, 19 sinalizados pelo CharAE seed
      42.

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
- [x] Cartão do Space gerado por `space_front_matter()` em
      `source/space_bundle.py`, sem depender do README (`8c384ab`): os 4 erros
      da suíte da `master` desde `024b850` sumiram.

#### Plano da demonstração

![Fluxo da demonstração e do fine-tuning](doc/figures/demo.png)

Prioridade: o `--replay` vem antes do modo ao vivo. A apresentação não pode
depender de daemon Docker funcionando na sala; o replay com um log gravado é
determinístico e reproduzível.

- [x] Monitor ao vivo na página estática (09/12/2026): resolvedor simulado com
      três cenários, regra de alerta por zona, aviso na tela e fila do suporte,
      e acompanhamento do arquivo de log de um resolvedor real no Chrome e no
      Edge (`web/monitor.js`, `tests/test_web_monitor.py`).
- [x] `python -m source.export_web` (`6bf4fe2`): pesos do CharAE em JSON
      (float32 em base64), vocabulário, limiar e estatísticas do score.
- [x] Página estática em `web/` (`7f44642`; interface nova em `401be62`), sem
      dependência: CharAE v2 e v3 lado a lado, mapa de erro por caractere e aba
      de análise de log dnsmasq, BIND9 ou Unbound, sem o log sair do navegador.
      Paridade Python × JavaScript em `tests/test_web_parity.py`.
- [x] Publicação no GitHub Pages pela branch `gh-pages` com
      `scripts/demo/publish-pages.sh` (`git subtree split` de `web/`, sempre
      fast-forward), em vez de workflow: o token do `gh` não tem o escopo
      `workflow`. No ar em <https://pessoa736.github.io/SixEyesDNS/> desde
      09/12; a `gh-pages` é idêntica ao `web/` da `master` depois do merge da PR
      #3.
- [x] Seed 42 do CharAE conferida como representativa das três (FPR em nomes
      reais 1,3% contra 1,3% ± 0,1%; recall no laboratório 96,8% contra 97,5% ±
      0,6%): o `web/models/v3.json` publicado fica.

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
- [x] Mover o PDF da descrição do trabalho para `doc/info/` (`6d77920`).
- [x] Figuras do v3 com estilo único (`source/report_figures.py`; `6922a59`,
      `c49cb0a`): Okabe-Ito, fonte de pelo menos 11 pt, título com a conclusão,
      IC de Wilson; antes e depois, ROC em escala log e PR, distribuições, curva
      de operação, recall por família, alertas por 10 mil, famosos, erro por
      caractere, treino e seeds. Pipeline com o dataset-v3 (`d1d5023`,
      `c853a1c`).
- [x] `source/figure_index.py` com a lista única das figuras, percorrida pela
      galeria do README e pelo apêndice dos slides; `tests/test_figure_index.py`
      falha se um PNG ficar de fora (`d5ba94a`).
- [x] README reescrito com o v3 (`d5f5ecb`) e blocos gerados por
      `source/readme_blocks.py` com `--check` (`f80b41e`, `cad8c0c`);
      `doc/demonstracao.md` sobre a página estática (`f8a83ec`); capturas da
      demo (`ee491d2`, `b15b8b9`).
- [x] `source/slides.py` (`d5ba94a`, `fa9abc7`, `faa1f0b`): 8 slides com os
      números lidos de `results/`, frase de comparação calculada e apêndice com
      todas as figuras.
- [x] `doc/roteiro-apresentacao.md` reescrito (`333c2fc`, `e355159`): 8 slides
      em 9 min 30 s, demo terminando no monitor, plano B e perguntas prováveis.
- [x] PR #3 `v3-nomes-reais` → `master` aberta e mergeada pelo autor em
      09/12/2026 (`89fab27`).
- [x] Site pessoal: entrada do SixEyesDNS em `src/data/projects.json` num `git
      worktree` a partir de `origin/main` (`8ea331a` no repositório do site) e
      PR #6 aberta; o merge fica no bloco 7.
- [x] Estilo das figuras do v3 aplicado só dentro de cada função com
      `plt.rc_context` (`e01b80c`), em vez de mudar o `rcParams` global no
      import, o que quebrava um teste do v2.
- [x] Figuras finais do v3 com as três seeds, revisadas em grade no navegador
      (`ba0bad7`).
- [x] README refeito no formato de trabalho da disciplina, com base no README de
      um colega (`81caa66`, `fcd2ee1`): blocos gerados novos para treino,
      comparação CharAE × HybridAE, limiar nos nomes reais, famílias, estratos e
      infraestrutura (`91a6c3b`, `2e3ba50`), análise crítica em sete pontos,
      limitações e conclusão. Tem 40 KB com a galeria; o `--check` roda na
      suíte.

### Fase 6 — Robustez (nova)

Status: a regeneração e o retreino (itens abaixo) estão feitos; falta
variância (múltiplas seeds/splits) e CI, nos blocos 1 e 8 das pendências.

- [x] Regenerar `data/processed/` com o alinhamento corrigido e retreinar os
      três modelos (24/11/2026) — ver o histórico das Fases 2 e 3 para os
      números. Isso também fecha o teto de ROC-AUC 1 que impedia comparar
      CharAE e híbrido (ver [Hipótese do híbrido](#hipótese-do-híbrido)).
- [x] Análise crítica do v3 com a seed 42 (09/12/2026): população do FPR,
      formatos de infraestrutura, artefatos do laboratório, comparação com a
      entropia a FPR fixo nos nomes reais e o erro de estilo global das figuras.
      Resultado na seção [Análise crítica do
      v3](#análise-crítica-do-v3-09122026); os itens estão nos blocos 0 a 8.
