# Especificação científica — versão inicial

> Documento de planejamento. **Não contém resultados de experimentos.** As escolhas de parâmetros serão registradas antes de gerar resultados e o protocolo deverá ser atualizado se alguma hipótese mudar.

## 1. Problema e objetivos

**Título:** Vacinação em Anel versus Vacinação Aleatória: Efeito do Atraso na Detecção sobre a Contenção de Epidemias em um Modelo SEIR com Autômatos Celulares.

**Pergunta:** como o atraso na identificação de casos infecciosos modifica a diferença entre políticas de vacinação com priorização espacial ao redor de casos detectados e alocação aleatória de doses?

**Objetivo geral:** investigar, em um cenário sintético de transmissão por contato local, as consequências epidemiológicas e geométricas de duas regras de alocação de vacinas com o mesmo orçamento.

**Hipótese de trabalho:** a política em anel pode apresentar vantagens quando a transmissão é local e a detecção é rápida; a vantagem pode diminuir ou inverter-se quando o atraso aumenta. É uma hipótese, não um resultado antecipado.

## 2. Base epidemiológica — Keeling & Rohani

- Capítulo 1, seção 1.3: controle de doenças infecciosas (vacinação e intervenções direcionadas).
- Capítulo 2, seção 2.5: estados S, E, I e R do modelo SEIR.
- Capítulo 2, seção 2.7: modelos em tempo discreto.
- Capítulo 2, seção 2.8: justificação e parametrização.

O desenvolvimento usará **uma adaptação estocástica espacial** dessas ideias. Equações compartimentais homogêneas não devem ser apresentadas como idênticas à regra de transmissão local. O número básico de reprodução não será obtido por transposição direta de fórmulas inadequadas.

## 3. Autômato celular e transições

- **Domínio:** grade bidimensional `L x L`, uma pessoa fixa por célula, atualização simultânea.
- **Condições de contorno:** periódicas (toroidais) no cenário-base; justificar a escolha e discutir limites.
- **Vizinhança:** Moore (8 vizinhos) no cenário-base; Von Neumann poderá integrar uma sensibilidade.
- **Estados:** `S`, `E`, `I`, `R`. Registros de vacina e detecção serão **variáveis auxiliares**, não uma substituição incorreta do estado epidemiológico.
- **Infecção:** para `k_I` vizinhos infecciosos, `P(S->E)=1-(1-beta)^k_I` no cenário sem proteção.
- **Latência:** `P(E->I)=sigma` por passo.
- **Recuperação:** `P(I->R)=gamma` por passo.
- **Passo temporal:** definido previamente, idealmente 1 dia no cenário sintético; compatibilizar com todos os parâmetros.
- **Sincronia:** eventos do passo `t+1` calculados sem alterações prematuras do estado em `t`.

## 4. Detecção

O sistema observará apenas casos **detectados**, nunca o estado verdadeiro de todas as células para decidir a política.

- Registrar o passo de entrada em `I` para cada célula.
- Aplicar um atraso `d` entre o início da infecciosidade e a elegibilidade para detecção.
- Considerar um parâmetro opcional de probabilidade de detecção `q`, claramente documentado.
- Casos que se recuperam antes da detecção não devem ser tratados como se ainda fossem detectáveis, salvo hipótese explicitamente declarada.
- A detecção serve para direcionar vacinas; **isolamento não será acionado automaticamente**, para não misturar duas intervenções.

## 5. Vacinação e comparabilidade

**Três braços:** sem vacinação; aleatória; em anel.

- **Vacinação em anel:** prioriza pessoas elegíveis próximas (raio definido) de casos detectados.
- **Vacinação aleatória:** sorteia pessoas elegíveis segundo o mesmo critério de informação disponível.
- **Orçamento:** igual limite de doses por passo e igual limite total entre as estratégias.
- **Início das campanhas:** regra temporal equivalente, definida sem acesso à evolução futura da epidemia.
- **Sem conhecimento perfeito:** uma pessoa em `E` ou `I` ainda não detectada pode receber uma dose sem que a política saiba seu estado verdadeiro.
- **Proteção:** aplicar eficácia `eta` e eventual atraso de proteção `tau` somente depois de explicitada sua semântica (por exemplo, redução de suscetibilidade); vacinação não reverte infecção pré-existente.
- **Escassez local:** explicitar de antemão se doses não utilizadas num anel serão guardadas ou realocadas a elegíveis fora dele. Registrar doses realmente aplicadas.

## 6. Experimentos planejados

| Grupo | Comparação | Variável de interesse |
|---|---|---|
| A | Sem vacinação × aleatória × em anel | Política de intervenção |
| B | Mesmas políticas sob diferentes atrasos | `d`, atraso de detecção |
| C | Anel de diferentes raios | Raio de busca por elegíveis |
| D (sensibilidade) | Eficácia/cobertura | Robustez das conclusões |

Executar um conjunto de repetições Monte Carlo por cenário, inicialmente **30 réplicas** como meta de planejamento, verificando se a precisão das estimativas é suficiente. Usar sementes registradas e comparar resultados sem confundir médias, desvios-padrão e intervalos de confiança.

**Parâmetros epidemiológicos numéricos:** ainda não definidos. **Não afirmar calibração clínica** sem fonte e método correspondente.

## 7. Resultados e métricas

- Incidência acumulada (número de `S->E`), pico de `I`, passo do pico, extensão temporal da epidemia.
- Doses administradas, doses efetivas no sentido do modelo e casos simulados evitados relativamente ao controle.
- Tamanho/quantidade de agrupamentos; mapas de estados no tempo.
- Estimativas box-counting e diagnóstico do ajuste em escalas discretas.
- Resumos por cenário, intervalos de confiança e, quando adequado, comparação pareada por réplicas com condições iniciais equivalentes.

## 8. Dimensão de similaridade — Schiff, capítulo 1

A seção 1.5 apresenta a dimensão de similaridade para estruturas autossimilares; a seção 1.5.1 (dimensão de Kolmogorov) descreve estimação por contagem de caixas.

Em múltiplas escalas `epsilon`, contar caixas que interceptam um conjunto espacial (por exemplo, o contorno da região com células E/I). A inclinação de `log N(epsilon)` em função de `log(1/epsilon)` dará uma **estimativa finita**, acompanhada da faixa de escalas e qualidade do ajuste.

Não equiparar automaticamente "imagem irregular" a "fractal". Não estimar quando o conjunto estiver vazio ou houver poucas escalas válidas. Avaliar viés devido ao tamanho da grade e à ocupação, além de conferir manualmente exemplos sintéticos (linha, superfície preenchida) antes de analisar epidemias.

## 9. Testes obrigatórios

1. Conservação de população: `S+E+I+R=L^2` em todos os passos.
2. Transições permitidas: apenas S->E, E->I, I->R no modelo básico.
3. Sincronia: nenhuma célula deve completar duas transições epidemiológicas no mesmo passo.
4. Contornos periódicos: contagem de vizinhos correta nas bordas e cantos.
5. Casos de borda: `beta=0` não cria novos casos; `sigma=0` bloqueia `E->I`; `gamma=0` bloqueia recuperação.
6. Vacinação: doses nunca ultrapassam o orçamento; eficácia e atraso de proteção obedecem às regras.
7. Detecção: nenhum caso aparece como detectado antes do atraso estabelecido.
8. Aleatoriedade: mesma semente e mesma configuração reproduzem saída determinística no ambiente fixado.
9. Box-counting: resultados controlados em máscaras sintéticas; resultados indefinidos tratados explicitamente.
10. Auditoria: valores do artigo extraídos de CSV/figuras efetivamente produzidos, sem preenchimento manual fictício.

## 10. Limitações e integridade científica

O modelo não representa uma recomendação real de vacinação. Ele desconsidera, inicialmente, mobilidade, heterogeneidade social, sazonalidade, subnotificação complexa e redes de contato reais. A modelagem simplificada de eficácia vacinal e detecção será explicitada. Não atribuir eficácia clínica a políticas de vacinação usando apenas um cenário sintético.
