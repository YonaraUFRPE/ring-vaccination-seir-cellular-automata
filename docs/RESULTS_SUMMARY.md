# Síntese verificável dos resultados — 360 simulações SEIR espaciais

**Estudo:** Detecção tardia e inversão de desempenho entre vacinação em anel e aleatória em um modelo SEIR espacial  
**Repositório:** [YonaraUFRPE/ring-vaccination-seir-cellular-automata](https://github.com/YonaraUFRPE/ring-vaccination-seir-cellular-automata)  
**Base dos resultados:** arquivos CSV produzidos pelo experimento completo e pelo módulo de sensibilidade; dados sintéticos, sem calibração clínica.  
**Protocolo:** [`METHODOLOGY.md`](METHODOLOGY.md).

> **Resumo principal.** Nas condições simuladas, a vacinação em anel apresentou muito menos infecções acumuladas do que a aleatória quando o atraso na detecção foi de **0 ou 2 dias**. Com **5 ou 8 dias**, a aleatória apresentou menos infecções no dia 180. No atraso de 5 dias, o sinal da diferença também variou conforme o dia de avaliação. Essas observações são específicas das hipóteses e do horizonte temporal adotados.

## 1. Delineamento e integridade da base

| Item | Resultado conferido |
|---|---:|
| Estratégias | 3 (`none`, `random`, `ring`) |
| Atrasos na detecção | 4 (0, 2, 5, 8 dias) |
| Réplicas por cenário | 30 |
| Total de execuções | **360** |
| População em cada execução | 6.400 indivíduos |
| Horizonte | Dias 0 a 180 |
| Registros em `simulation_runs.csv` | **360** |
| Linhas em `daily_trajectories.csv` | **65.160** |
| Registros em `spatial_measurements.csv` | **7.920** |
| Sementes distintas | **30**, reutilizadas entre cenários para pareamento |

Os controles sem vacinação com quatro atrasos reproduzem **as mesmas 30 trajetórias**, pois a detecção, isoladamente, não altera a epidemia nesse braço. Não se deve contar os 120 registros de controle como 120 realizações independentes.

## 2. Desfecho principal: infecções acumuladas até o dia 180

**Tabela 1.** Médias das 30 réplicas por cenário. A taxa de ataque é a razão entre infecções acumuladas e população total; inclui os oito indivíduos infecciosos iniciais. Valores arredondados para uma casa decimal.

| Atraso (dias) | Política | Infecções acumuladas, média | Taxa de ataque (%) | Doses administradas, média |
|---:|---|---:|---:|---:|
| 0 | Sem vacinação | 4.358,8 | 68,1 | 0,0 |
| 0 | Aleatória | 3.457,4 | 54,0 | 640,0 |
| 0 | **Em anel** | **62,4** | **1,0** | **186,9** |
| 2 | Sem vacinação | 4.358,8 | 68,1 | 0,0 |
| 2 | Aleatória | 3.505,1 | 54,8 | 640,0 |
| 2 | **Em anel** | **425,9** | **6,7** | **463,4** |
| 5 | Sem vacinação | 4.358,8 | 68,1 | 0,0 |
| 5 | **Aleatória** | **3.537,6** | **55,3** | **640,0** |
| 5 | Em anel | 3.692,2 | 57,7 | 640,0 |
| 8 | Sem vacinação | 4.358,8 | 68,1 | 0,0 |
| 8 | **Aleatória** | **3.534,2** | **55,2** | **640,0** |
| 8 | Em anel | 4.206,7 | 65,7 | 640,0 |

Aos 180 dias, a intervenção em anel reduziu fortemente o número cumulativo médio de infecções nos atrasos de zero e dois dias, mas não manteve vantagem nos atrasos de cinco ou oito dias. O experimento não avaliou todos os atrasos intermediários, portanto **não permite definir um limiar exato de mudança de desempenho**.

### 2.1 Comparação pareada entre vacinação em anel e aleatória

Definição: **Δ = infecções em anel − infecções com vacinação aleatória**, para a mesma réplica e o mesmo atraso. **Δ negativo** significa menos infecções no anel.

**Tabela 2.** Diferenças médias pareadas e intervalos de confiança bilaterais de 95% (*t* de Student, 30 pares; valores arredondados).

| Atraso (dias) | Diferença média Δ | Limite inferior IC95% | Limite superior IC95% | Menor média de infecções |
|---:|---:|---:|---:|---|
| 0 | **−3.395,0** | −3.462,2 | −3.327,9 | Em anel |
| 2 | **−3.079,2** | −3.291,9 | −2.866,5 | Em anel |
| 5 | **+154,6** | +10,1 | +299,2 | Aleatória |
| 8 | **+672,5** | +597,1 | +747,9 | Aleatória |

A estimativa de 5 dias é mais próxima de zero do que as demais e deve receber atenção especial à **janela temporal** e à **assimetria das réplicas**. Os IC95% descrevem incerteza amostral **condicional aos parâmetros simulados**, sem ajuste para múltiplas comparações.

## 3. Doses, extinção observada e casos ainda ativos

**Tabela 3.** Desfechos do braço em anel ao fim de 180 dias. Extinção é definida pela ausência simultânea de indivíduos em `E` e `I` em algum instante do acompanhamento.

| Atraso (dias) | Doses em anel, média | Extinções no anel | Expostos + infecciosos no dia 180, média |
|---:|---:|---:|---:|
| 0 | 186,9 | **30/30** | 0,0 |
| 2 | 463,4 | **19/30** | 49,5 |
| 5 | 640,0 | **0/30** | 438,4 |
| 8 | 640,0 | **0/30** | 464,0 |

Nos braços **aleatório** e **sem vacinação**, não houve extinção até o dia 180 em nenhuma das réplicas. Com detecção precoce, a política em anel também utilizou **menos doses** que a aleatória. Isso não é uma comparação de políticas com consumo efetivo idêntico, mas sim com **orçamento máximo idêntico** de 640 doses e **40 doses/dia**. Doses ociosas no anel não foram redistribuídas para fora dele.

O pico infeccioso e a incidência acumulada devem ser descritos como resultados **dentro do horizonte observado**: parte das epidemias continuava ativa ao final e, portanto, o valor acumulado no dia 180 pode ser inferior ao tamanho final do surto.

## 4. Sensibilidade ao horizonte de observação

A análise complementar reaproveitou as trajetórias completas e estimou Δ nos dias **90, 120, 150 e 180**, sem novas simulações.

**Tabela 4.** Diferenças médias pareadas de infecções acumuladas (`anel − aleatória`); valores negativos favorecem o anel.

| Atraso (dias) | Dia 90 | Dia 120 | Dia 150 | Dia 180 |
|---:|---:|---:|---:|---:|
| 0 | −816,7 | −1.483,0 | −2.339,7 | −3.395,0 |
| 2 | −733,8 | −1.363,9 | −2.148,7 | −3.079,2 |
| 5 | **−241,3** | **−198,5** | **−43,9** | **+154,6** |
| 8 | +68,8 | +213,0 | +413,6 | +672,5 |

### 4.1 O caso de cinco dias

| Dia | Diferença média | IC95% |
|---:|---:|---|
| 90 | −241,3 | [−286,3; −196,3] |
| 120 | −198,5 | [−288,7; −108,3] |
| 150 | −43,9 | [−163,7; +76,0] |
| 180 | +154,6 | [+10,1; +299,2] |

A diferença média cruzou o zero **por volta do dia 157** nas séries diárias, mas esse ponto de cruzamento é **descritivo** e não deve ser tratado como limiar estatístico ou predição geral. No dia 150, o intervalo incluía zero; no dia 180, a média ficou positiva e o IC95% apresentou limite inferior pouco acima de zero. Esse resultado evidencia que uma comparação pontual, sem esclarecer o horizonte, pode alterar a interpretação da superioridade relativa.

**Fonte dos dados desta seção:** `experiments/sensitivity/temporal_paired.csv`, conferida contra `experiments/results/daily_trajectories.csv`.

## 5. Análise espacial por contagem de caixas

A abordagem de *box-counting* foi aplicada à região ativa (`E ∪ I`) e à sua fronteira em **11 instantes**, totalizando **360 × 11 × 2 = 7.920 medições**.

### 5.1 Diagnóstico de qualidade no conjunto original

| Classificação do ajuste | Registros | Proporção aproximada |
|---|---:|---:|
| `ok` | **3.034** | **38,3%** |
| `weak_fit` | 4.556 | 57,5% |
| `empty` | 278 | 3,5% |
| `constant_box_count` | 52 | 0,7% |
| **Total** | **7.920** | **100%** |

A maior parte das medições **não** atendeu ao critério operacional de ajuste. A ausência de ajuste adequado é particularmente plausível quando há poucos indivíduos ativos ou padrões sem variação mensurável entre escalas; isso **não demonstra** que a propagação seja fractal.

### 5.2 Sensibilidade à seleção das escalas

**Tabela 5.** Regressões refeitas com as contagens de caixas originalmente calculadas; origem das caixas e mapas mantidos.

| Conjunto | Lados das caixas (células) | Ajustes `ok` | Taxa de aceitação |
|---|---|---:|---:|
| Menores | 2, 4, 5, 8, 10 | **4.518 / 7.920** | **57,0%** |
| Original | 2, 4, 5, 8, 10, 16, 20 | **3.034 / 7.920** | **38,3%** |
| Maiores | 5, 8, 10, 16, 20 | **2.520 / 7.920** | **31,8%** |

Nos pares de medições para os quais **ambos os ajustes** eram aceitos, a mudança absoluta média da dimensão estimada foi aproximadamente **0,065** com escalas menores (`n = 2.984` comparações) e **0,071** com escalas maiores (`n = 2.516`). Esses números são diferenças entre regressões em uma grade finita, não medidas de erro em relação a uma dimensão fractal verdadeira.

As dimensões das máscaras `active` e `frontier` coincidiram nos snapshots avaliados, de modo que **não fornecem evidência espacial independente nesse conjunto de escalas**. Snapshots da mesma réplica também são correlacionados; não devem ser tratados como observações epidemiológicas independentes para inferências globais.

**Fontes:** `spatial_measurements.csv`, `spatial_summary.csv`, `spatial_scale_summary.csv` e `spatial_scale_agreement.csv`.

## 6. Interpretação e alcance das conclusões

**Interpretação compatível com os resultados:** a rapidez da detecção afeta o desempenho de uma política dependente da localização de casos. Uma hipótese mecanística plausível é que, com identificação precoce, parte relevante dos indivíduos suscetíveis ainda esteja próxima dos casos observados; quando a detecção é tardia, a propagação pode ter ultrapassado o alcance espacial do anel. Essa hipótese é **coerente com as regras do simulador**, mas mecanismos individuais não foram isolados experimentalmente.

**Limites que precisam acompanhar qualquer citação:**

1. **Parâmetros hipotéticos e população sintética:** o trabalho não estima risco clínico, eficácia real de vacina ou impacto em uma população específica.
2. **Contato espacial simplificado:** não há mobilidade, heterogeneidade de redes, diferenças etárias, introdução externa de casos, imunidade prévia ou sazonalidade.
3. **Consumo distinto de doses:** igualdade de teto financeiro/logístico não implica igual número de vacinas aplicadas.
4. **Horizonte de 180 dias:** epidemias ainda ativas impedem equiparar o acumulado observado ao tamanho final da epidemia.
5. **Inferência condicional:** 30 réplicas por cenário, ICs t sujeitos a assimetria, reuso deliberado de sementes e ausência de correção para comparações múltiplas.
6. **Geometria exploratória:** escolha das escalas modifica a aceitação dos ajustes; resultados não comprovam fractalidade.

**Síntese:** não existe, com base apenas nesse experimento, justificativa para declarar uma estratégia universalmente superior. A contribuição é evidenciar uma **interação entre atraso de detecção, política de alocação e horizonte de observação** em um ambiente computacional controlado.

## 7. Figuras e rastreabilidade

A execução completa com `python -m src.main --mode all` gerou sete tipos de figuras, disponíveis em PNG e PDF:

| Identificador | Arquivo-base em `figures/` | Conteúdo |
|---|---|---|
| 01 | `01_curvas_seir` | Evolução dos estados SEIR |
| 02 | `02_infecciosos_estrategias` | Comparação de infecciosos por estratégia |
| 03 | `03_taxa_ataque_atrasos` | Taxa de ataque e atraso |
| 04 | `04_diferenca_pareada` | Contrastes pareados de estratégias |
| 05 | `05_doses_administradas` | Utilização real de doses |
| 06 | `06_dimensao_boxcounting` | Dimensão operacional estimada |
| 07 | `07_qualidade_boxcounting` | Diagnósticos de qualidade espacial |

O gráfico adicional de **sensibilidade temporal** e o esquema geométrico da vacinação em anel constam no manuscrito localizado em [`../article/`](../article/). Seus arquivos podem ser mantidos também na pasta de figuras se desejado; não são confundidos com as sete saídas automáticas de `visualization.py`.

### Como reproduzir

Na raiz do projeto, em PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m src.main --mode all
.\.venv\Scripts\python.exe -m src.sensitivity
```

Os resultados numéricos acima foram conferidos contra os arquivos `simulation_runs.csv`, `paired_strategies.csv`, `daily_trajectories.csv`, `spatial_measurements.csv` e os quatro arquivos de sensibilidade. **Os dados em `smoke_test/` e `figures/demo/` são exclusivamente de teste/demonstração e não fundamentam o artigo.**

## 8. Fontes científicas e documentação relacionada

O enquadramento teórico do SEIR e da transmissão espacial deriva de Keeling & Rohani, enquanto a interpretação limitada da dimensão por contagem de caixas dialoga com Schiff. Para citações completas, consulte [`REFERENCES.md`](REFERENCES.md) e o artigo. Materiais principais:

- Keeling, M. J. & Rohani, P. *Modeling Infectious Diseases in Humans and Animals*. Princeton University Press (2008). https://doi.org/10.1515/9781400841035
- Schiff, J. L. *Cellular Automata: A Discrete View of the World*. Wiley (2007). https://doi.org/10.1002/9781118032381
- Henao-Restrepo, A. M. et al. Efficacy and effectiveness of an rVSV-vectored vaccine in preventing Ebola virus disease... *The Lancet* **389**, 505–518 (2017). https://doi.org/10.1016/S0140-6736(16)32621-6
- Kretzschmar, M. E. et al. Impact of delays on effectiveness of contact tracing strategies for COVID-19: a modelling study. *The Lancet Public Health* **5**, e452–e459 (2020). https://doi.org/10.1016/S2468-2667(20)30157-2

> **Integridade documental:** o arquivo [`PROJECT_SPEC.md`](PROJECT_SPEC.md) foi criado durante o planejamento e pode conter metas iniciais diferentes do protocolo realizado. Este `RESULTS_SUMMARY.md` e o [`METHODOLOGY.md`](METHODOLOGY.md) registram os resultados e as decisões efetivamente utilizados na rodada completa; eventuais alterações futuras devem ser documentadas com nova versão dos dados e do código.
