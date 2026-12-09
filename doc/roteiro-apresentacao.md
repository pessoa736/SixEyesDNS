# Roteiro da apresentação

Terça, 15/12/2026, 16h50. Limite de 10 minutos; o roteiro fecha em **9 min 30 s**
para sobrar folga. Slides: [doc/apresentacao.pdf](apresentacao.pdf), gerados por
`python -m source.slides` a partir de `results/evaluation-v3`. O apêndice do PDF
tem todas as figuras e só é aberto se houver pergunta. O requisito está em
[doc/info/Descricao_do_Trabalho.md](info/Descricao_do_Trabalho.md): introdução ao
problema, tecnologias e abordagens, resultados e demonstração prática. Docker,
geração do dataset e treino não entram na fala.

## Tempo por slide

| Slide | Tempo | Acumulado | Mensagem que precisa ficar |
|---|---:|---:|---|
| 1. Título | 0:20 | 0:20 | quem sou, o tema e a categoria |
| 2. O problema | 1:00 | 1:20 | DNS atravessa o firewall; ataque rotulado é raro |
| 3. Dados | 1:20 | 2:40 | laboratório sintético mais nomes reais, divididos por marca |
| 4. Modelos | 1:20 | 4:00 | três autoencoders, score = erro de reconstrução, limiar P99 |
| 5. O achado | 1:30 | 5:30 | o v2 recusava `google.com`; os dados resolveram |
| 6. Resultados | 1:20 | 6:50 | autoencoders muito acima dos baselines; ler a tabela |
| 7. Demonstração | 2:00 | 8:50 | a página roda no navegador, ao vivo |
| 8. Limites e conclusões | 0:40 | 9:30 | o que o modelo não faz e o próximo passo |

## Fala por slide

**1. Título.** "Boa tarde. Sou Davi dos Santos Passos e vou apresentar o
SixEyesDNS, detecção de anomalias em consultas DNS com autoencoders, na categoria
Autoencoders para Anomalias e Ruído."

**2. O problema.** O DNS quase sempre passa pelo firewall, então serve de canal
discreto: no tunelamento, os dados vão codificados nos subdomínios. Mostrar os dois
exemplos do slide. Ataques rotulados são raros, por isso o modelo aprende só o
normal e mede o quanto cada nome foge dele.

**3. Dados.** Um laboratório em Docker com três servidores DNS gera o tráfego e os
rótulos, com sete famílias de túnel. Como o vocabulário do laboratório é fechado,
acrescentei nomes reais do ranking Tranco, divididos **por marca**: o teste só tem
marcas que o modelo nunca viu. Os túneis também aparecem sob domínios reais, os
enxertos, para que o TLD não entregue a resposta. O treino usa só normais.

**4. Modelos.** O CharAE reconstrói os 64 caracteres passando por 16 números; o
DenseAE, 42 atributos; o HybridAE, os dois. O score é o erro de reconstrução
padronizado, e o limiar é o percentil 99 dos normais da validação, nunca do teste.
Entropia de Shannon e Isolation Forest são os baselines.

**5. O achado.** Esta é a parte central. Treinado só com o laboratório, o CharAE
sinalizava quase todos os nomes reais, `google.com` incluído: ele decorou o
vocabulário fictício e detectava **novidade**, não **aleatoriedade**. Comparei duas
correções, mudar a arquitetura ou mudar os dados, e mudar os dados resolveu. Ler o
número do slide e apontar a figura dos domínios famosos.

**6. Resultados.** Ler uma linha de cada vez: FPR em nomes reais, recall no
laboratório e sob domínio real. Os baselines deixam passar cerca de metade dos
túneis ou mais. Fechar com a frase do rodapé, que compara CharAE e HybridAE pelos
números, sem eleger um vencedor que os dados não mostram.

**7. Demonstração.** Trocar para a aba do navegador já aberta em
<https://pessoa736.github.io/SixEyesDNS/>. Clicar nos exemplos, nesta ordem:

1. `google.com`: v2 suspeita, v3 normal. É o antes e depois do slide 5;
2. `sigaa.ufrn.br`: o mesmo efeito com um domínio da casa;
3. `6222f8b896.cdn.nuvem.test`: hash de CDN legítimo, normal nos dois;
4. `mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com`: payload base32, suspeita nos dois;
   apontar o mapa de erro por caractere;
5. aba **Analisar log**, botão do log de exemplo: a zona `t.syncfeed` aparece no
   topo, com todas as consultas sinalizadas.

Dizer que nada sai do navegador: o log é lido localmente.

**8. Limites e conclusões.** O que define o normal são os dados. O modelo vê só o
nome, então túneis curtos escapam; o tráfego do laboratório é sintético; o score
prioriza análise humana e não bloqueia. Próximo passo: agregar consultas por zona
ao longo do tempo. "Obrigado, fico à disposição para perguntas."

## Antes de começar

- Na véspera, rodar `python -m source.slides` e conferir que o PDF tem 8 slides
  antes do apêndice.
- Abrir a demo no navegador, esperar o limiar P99 aparecer nos dois modelos e
  deixar a aba pronta; com a página carregada, ela funciona sem internet.
- Levar o PDF num pendrive e no celular.

## Plano B

- **Sem internet:** a página já carregada continua funcionando. Se a aba fechou,
  servir `web/` localmente com `python -m http.server -d web` e abrir
  `http://127.0.0.1:8000`.
- **Sem o notebook:** mostrar a captura `doc/figures/demo-web.png`, que está no
  apêndice, e narrar os quatro exemplos.
- **Tempo apertado:** cortar a aba de log da demonstração; o slide 8 vira uma
  frase.

## Perguntas prováveis

**Por que autoencoder e não um classificador?** Ataques rotulados são raros e
mudam; o autoencoder aprende o normal e marca o que foge dele, inclusive famílias
que não existiam no treino. Aqui os rótulos servem só para avaliar.

**O modelo não decorou o Tranco?** O split é por marca: `google.com` e
`google.com.br` ficam no mesmo conjunto, e o teste só tem marcas nunca vistas. O
FPR do slide 6 é medido nelas.

**Como o limiar foi escolhido?** Percentil 99 dos normais da validação. O teste
nunca escolhe nada. A curva de operação do apêndice mostra o que acontece ao mover
o limiar.

**O TLD não virou atalho?** Os enxertos colocam túneis sob domínios reais. Ainda
assim, um classificador que olha só o TLD tem AUC de 0,70 no teste; é um limite
declarado no README. O dataset-v1 teve um atalho pior, todas as suspeitas em
`.tunnel`, que foi medido e removido.

**Por que o tipo DNS não é feature?** Seria um atalho do tipo "TXT é suspeito" e
não generaliza; o modelo vê só o nome.

**E um atacante que usa subdomínios curtos?** É a família que mais escapa. Um nome
curto carrega pouca informação; o caminho é olhar a zona ao longo do tempo.

**CharAE ou HybridAE?** Responder com a frase do slide 6 e a tabela do README, que
traz média e desvio das três seeds. A hipótese do híbrido era que mais informação
para reconstruir ajudaria a achar suspeitas; dizer com honestidade o que os
números mostraram.

**Por que três seeds?** Para mostrar que o resultado não depende da inicialização.

**A página usa o mesmo modelo do relatório?** Sim: os pesos são exportados do
checkpoint e um teste exige o mesmo score do PyTorch, com diferença menor que 1e-4.

**Por que os nomes do Tranco não estão no repositório?** Licença dos provedores da
lista. O repositório tem o script que baixa a lista pelo ID e confere o sha256.

**O fine-tuning resolve o problema dos nomes reais?** Não foi medido. O v3 resolve
retreinando com nomes reais; a adaptação continua disponível na interface local.

## Perguntas para treinar sozinho

Responder em voz alta, sem olhar o README:

1. Por que um gargalo de 16 números faz o v2 detectar novidade e não
   aleatoriedade?
2. Por que dividir os nomes reais por marca, e não por domínio?
3. O que os enxertos impedem?
4. No autoencoder mascarado da prévia, por que somar a surpresa dos caracteres
   funcionou melhor que tirar a média, e o que aconteceria se a rede visse o
   próprio caractere que tenta prever?
