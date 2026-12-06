
# Detecção tardia e inversão de desempenho entre vacinação em anel e aleatória em um modelo SEIR espacial

**Simulação epidemiológica com autômatos celulares, estratégias de vacinação e análise de sensibilidade temporal e espacial.**

**Autora:** Yonara Mirelly Araújo da Silva  
**Instituição:** Universidade Federal Rural de Pernambuco (UFRPE)  
**Curso:** Bacharelado em Sistemas de Informação  
**Disciplinas:** Fundamentos de Autômatos Celulares e Epidemiologia  
**Período:** 2026.2

---

## Sobre o projeto

Este repositório apresenta um simulador epidemiológico estocástico, desenvolvido em Python, que combina o modelo compartimental **SEIR (Suscetível–Exposto–Infeccioso–Recuperado)** com um autômato celular bidimensional.

O objetivo é investigar como o **atraso na detecção de indivíduos infecciosos** modifica o desempenho relativo de duas políticas de vacinação:

- **Vacinação em anel:** prioriza posições próximas de casos previamente detectados.
- **Vacinação aleatória:** distribui doses entre indivíduos elegíveis sem utilizar a localização dos casos.

Uma terceira condição, sem vacinação, funciona como controle.

O estudo considera explicitamente a distribuição espacial dos indivíduos, a transmissão local, a detecção de casos e o tempo necessário para a proteção vacinal tornar-se efetiva.

Foram realizadas **360 simulações Monte Carlo**, combinando três estratégias, quatro atrasos de detecção e 30 réplicas por cenário.

A implementação foi estruturada em módulos independentes, permitindo reproduzir os experimentos, gerar figuras científicas e realizar análises estatísticas e espaciais.

> **Nota científica:** trata-se de um estudo computacional exploratório, com população sintética e parâmetros hipotéticos. Os resultados não constituem previsões epidemiológicas reais nem recomendações clínicas de vacinação.

---

## Objetivo

Avaliar o efeito do atraso na detecção sobre a contenção de epidemias simuladas, comparando a vacinação em anel com a vacinação aleatória sob os mesmos limites máximos de doses.

A pergunta central do estudo é:

**Como a oportunidade da detecção modifica o desempenho relativo de estratégias de vacinação espacialmente direcionadas e aleatórias?**

Além do número acumulado de infecções, foram analisados o consumo de doses, a extinção observada, a evolução temporal e as características geométricas das regiões com infecção ativa.

---

## Principais resultados

Os experimentos revelaram que a estratégia com menor número de infecções acumuladas depende do atraso na detecção.

Com detecção imediata ou em dois dias, a vacinação em anel apresentou menor número médio de infecções. Entretanto, nos cenários com cinco e oito dias de atraso, a vacinação aleatória apresentou resultados inferiores em infecções acumuladas até o dia 180.

### Infecções acumuladas até o dia 180

| Atraso na detecção | Sem vacinação | Vacinação aleatória | Vacinação em anel |
|:---:|---:|---:|---:|
| 0 dias | 4.358,8 | 3.457,4 | **62,4** |
| 2 dias | 4.358,8 | 3.505,1 | **425,9** |
| 5 dias | 4.358,8 | **3.537,6** | 3.692,2 |
| 8 dias | 4.358,8 | **3.534,2** | 4.206,7 |

*Valores correspondentes às médias de 30 réplicas por cenário, em uma população sintética de 6.400 indivíduos.*

### Efeito do atraso na vacinação em anel

A comparação pareada entre as duas estratégias demonstrou diferenças expressivas nos cenários de detecção precoce.

| Atraso | Diferença média (anel − aleatória) | IC95% |
|:---:|---:|---|
| 0 dias | −3.395,0 | [−3.462,2; −3.327,9] |
| 2 dias | −3.079,2 | [−3.291,9; −2.866,5] |
| 5 dias | +154,6 | [+10,1; +299,2] |
| 8 dias | +672,5 | [+597,1; +747,9] |

Valores negativos indicam menos infecções acumuladas com vacinação em anel.

Os intervalos de confiança representam a variabilidade estocástica entre réplicas, condicionada à configuração do modelo.

### Visualização dos resultados

![Taxa de ataque por atraso de detecção](figures/03_taxa_ataque_atrasos.png)

*Figura 1. Taxa de ataque acumulada nas estratégias avaliadas em função do atraso na detecção.*

![Comparação pareada das estratégias](figures/04_diferenca_pareada.png)

*Figura 2. Diferenças pareadas entre vacinação em anel e aleatória, considerando os atrasos investigados.*

As demais figuras estão disponíveis na pasta [`figures/`](figures/).

### Análise de sensibilidade

Foi realizada uma análise complementar para avaliar a estabilidade dos resultados nos dias 90, 120, 150 e 180.

No cenário com atraso de cinco dias, a diferença média de infecções entre as estratégias mudou de:

- **−241,3 infecções no dia 90**
- **−198,5 infecções no dia 120**
- **−43,9 infecções no dia 150**
- **+154,6 infecções no dia 180**

Esse comportamento indica que a interpretação do desempenho relativo pode depender do horizonte temporal considerado.

A análise espacial por *box-counting* também apresentou sensibilidade à escolha dos tamanhos das caixas, com proporções de ajustes aceitos de 38,3% no conjunto original, 57,0% com escalas menores e 31,8% com escalas maiores.

Essas estimativas são utilizadas como descritores exploratórios de padrões espaciais em grade finita, sem pretensão de comprovar fractalidade.

Resultados adicionais estão documentados em [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md).

---

## Modelo epidemiológico

O simulador utiliza um autômato celular bidimensional de **80 × 80 posições**, correspondente a 6.400 indivíduos.

Cada célula assume um dos quatro estados epidemiológicos:

| Estado | Significado |
|:---:|---|
| S | Suscetível à infecção |
| E | Exposto, mas ainda não infeccioso |
| I | Infeccioso |
| R | Recuperado |

As atualizações são síncronas, em passos diários, com vizinhança de Moore e condições de contorno periódicas.

### Regra de transmissão

A probabilidade de um indivíduo suscetível tornar-se exposto depende da quantidade de vizinhos infecciosos:

$$
P(S \rightarrow E \mid k_I)
=1-(1-\beta)^{k_I}
$$

Em que:

- $\beta$ representa a probabilidade de transmissão por contato local em um passo;
- $k_I$ corresponde ao número de vizinhos infecciosos.

As demais transições epidemiológicas são:

$$
P(E \rightarrow I)=\sigma
$$

$$
P(I \rightarrow R)=\gamma
$$

A vacinação modifica a suscetibilidade somente após o período definido para ativação da proteção. A detecção constitui uma variável de observação separada do estado epidemiológico verdadeiro.

Essa separação evita que a estratégia de vacinação em anel tenha acesso antecipado à localização de casos ainda não detectados.

### Parâmetros do cenário experimental

| Parâmetro | Valor |
|---|---|
| Grade | 80 × 80 |
| População | 6.400 indivíduos |
| Vizinhança | Moore, 8 vizinhos |
| Condição de contorno | Toroidal |
| Transmissão ($\beta$) | 0,12 |
| Progressão E → I ($\sigma$) | 1/3 por dia |
| Recuperação I → R ($\gamma$) | 1/7 por dia |
| Infecciosos iniciais | 8 |
| Atrasos de detecção | 0, 2, 5 e 8 dias |
| Eficácia vacinal assumida | 85% |
| Ativação da proteção | 7 dias |
| Capacidade diária | 40 doses |
| Limite por simulação | 640 doses |
| Raio da vacinação em anel | 2 células |
| Horizonte experimental | 180 dias |
| Réplicas por cenário | 30 |
| Total de simulações | 360 |

Os parâmetros foram definidos para investigação metodológica e não representam calibração para uma doença infecciosa específica.

A descrição integral das regras, hipóteses e procedimentos está disponível em [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## Estrutura do repositório

```text
ring-vaccination-seir-cellular-automata/
|
|-- README.md
|-- requirements.txt
|-- ai_prompts_log.md
|-- .gitignore
|-- .gitattributes
|
|-- src/
|   |-- main.py
|   |-- config.py
|   |-- grid.py
|   |-- models.py
|   |-- detection.py
|   |-- vaccination.py
|   |-- simulation.py
|   |-- experiments.py
|   |-- statistics.py
|   |-- spatial.py
|   |-- sensitivity.py
|   `-- visualization.py
|
|-- tests/
|   |-- test_config.py
|   |-- test_grid.py
|   |-- test_models.py
|   |-- test_detection.py
|   |-- test_vaccination.py
|   |-- test_simulation.py
|   |-- test_experiments.py
|   |-- test_statistics.py
|   |-- test_spatial.py
|   `-- test_visualization.py
|
|-- experiments/
|   |-- demo/
|   |-- smoke_test/
|   |-- results/
|   |-- summaries/
|   |-- sensitivity/
|   `-- experiment_manifest.json
|
|-- figures/
|   |-- demo/
|   |-- smoke_test/
|   |-- 01_curvas_seir.png / .pdf
|   |-- 02_infecciosos_estrategias.png / .pdf
|   |-- 03_taxa_ataque_atrasos.png / .pdf
|   |-- 04_diferenca_pareada.png / .pdf
|   |-- 05_doses_administradas.png / .pdf
|   |-- 06_dimensao_boxcounting.png / .pdf
|   `-- 07_qualidade_boxcounting.png / .pdf
|
|-- docs/
|   |-- METHODOLOGY.md
|   `-- RESULTS_SUMMARY.md
|
`-- article/
    `-- Artigo_SEIR_Vacinacao_Anel_Deteccao_Tardia.pdf
```

### Organização dos módulos

| Módulo | Responsabilidade |
|---|---|
| `config.py` | Parâmetros e configuração dos cenários |
| `grid.py` | Construção da grade e operações de vizinhança |
| `models.py` | Regras de transição do modelo SEIR |
| `detection.py` | Identificação de casos e atrasos de detecção |
| `vaccination.py` | Implementação das estratégias vacinais |
| `simulation.py` | Execução temporal do autômato celular |
| `experiments.py` | Organização e execução das réplicas |
| `statistics.py` | Estatística descritiva e comparações pareadas |
| `spatial.py` | Análise espacial por contagem de caixas |
| `sensitivity.py` | Sensibilidade temporal e espacial |
| `visualization.py` | Geração de gráficos e figuras |
| `main.py` | Interface principal de execução |

---

## Tecnologias utilizadas

O projeto foi desenvolvido em **Python 3.11+**, com as seguintes bibliotecas principais:

| Biblioteca | Aplicação |
|---|---|
| NumPy | Matrizes, operações vetorizadas e aleatoriedade |
| SciPy | Operações científicas e procedimentos estatísticos |
| pandas | Organização e análise dos dados experimentais |
| Matplotlib | Visualização dos resultados |
| pytest | Testes automatizados |

As dependências encontram-se em [`requirements.txt`](requirements.txt).

---

## Como executar

Os comandos devem ser executados na **raiz do repositório**, mantendo a estrutura de pacotes Python.

### 1. Clonar o projeto

```bash
git clone https://github.com/YonaraUFRPE/ring-vaccination-seir-cellular-automata.git
cd ring-vaccination-seir-cellular-automata
```

### 2. Criar o ambiente virtual

No Windows, usando PowerShell:

```powershell
py -m venv .venv
```

### 3. Instalar as dependências

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Executar uma demonstração

```powershell
.\.venv\Scripts\python.exe -m src.main --mode demo
```

Executa uma demonstração do funcionamento do modelo e produz uma figura ilustrativa.

### 5. Executar o teste de integração

```powershell
.\.venv\Scripts\python.exe -m src.main --mode smoke
```

O teste de integração realiza uma execução reduzida para verificar o fluxo entre simulador, experimentos, estatísticas e geração de figuras.

Seus resultados são armazenados separadamente e **não devem ser utilizados como resultados científicos definitivos**.

### 6. Reproduzir os experimentos completos

```powershell
.\.venv\Scripts\python.exe -m src.main --mode all
```

Esse comando executa as 360 simulações Monte Carlo previstas no delineamento e gera os resultados e as figuras correspondentes.

### 7. Executar a análise de sensibilidade

```powershell
.\.venv\Scripts\python.exe -m src.sensitivity
```

A análise utiliza os CSVs dos experimentos completos para avaliar a estabilidade temporal e a dependência das estimativas espaciais em relação às escalas.

Não é necessário repetir as 360 simulações para executar essa etapa.

### 8. Executar os testes automatizados

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Na execução local realizada durante o desenvolvimento, foram registrados:

**639 testes aprovados, sem falhas.**

Para Linux ou macOS, os comandos podem ser executados com `python3` e o ambiente virtual correspondente.

---

## Dados e resultados experimentais

Os arquivos produzidos pelas simulações são organizados nas seguintes pastas:

### `experiments/results/`

Contém os registros individuais e as séries completas:

- `simulation_runs.csv`: indicadores finais de cada simulação;
- `daily_trajectories.csv`: evolução temporal dos estados epidemiológicos;
- `spatial_measurements.csv`: medições espaciais por cenário, réplica e instante.

### `experiments/summaries/`

Contém as estatísticas agregadas:

- `scenario_summary.csv`;
- `paired_strategies.csv`;
- `daily_summary.csv`;
- `spatial_summary.csv`.

### `experiments/sensitivity/`

Contém as análises complementares:

- `temporal_summary.csv`;
- `temporal_paired.csv`;
- `spatial_scale_summary.csv`;
- `spatial_scale_agreement.csv`.

As sementes e os parâmetros experimentais permitem reproduzir as condições estocásticas do estudo.

O arquivo `experiments/experiment_manifest.json` registra informações sobre a execução experimental.

### Figuras científicas

A pasta [`figures/`](figures/) contém sete tipos de gráficos, exportados em PNG e PDF:

1. Evolução dos compartimentos SEIR;
2. Comparação dos indivíduos infecciosos entre estratégias;
3. Taxas de ataque segundo o atraso na detecção;
4. Diferenças pareadas entre vacinação em anel e aleatória;
5. Quantidade de doses administradas;
6. Dimensão espacial estimada por *box-counting*;
7. Qualidade dos ajustes de *box-counting*.

---

## Artigo científico

O artigo apresenta o referencial teórico, as equações do modelo, o protocolo de simulação, os resultados, a discussão e as limitações da abordagem.

**Título:** *Detecção tardia e inversão de desempenho entre vacinação em anel e aleatória em um modelo SEIR espacial.*

O manuscrito está disponível em:

- **[Artigo completo em PDF — GitHub](article/Artigo_SEIR_Vacinacao_Anel_Deteccao_Tardia.pdf)**
- **[Artigo científico — Google Drive](https://drive.google.com/drive/folders/1u2MuG79ljSd7EhYRopxNXwNiJCrHlY5D)** (pasta compartilhada contendo o arquivo)

A documentação complementar está disponível em:

- [Metodologia computacional](docs/METHODOLOGY.md)
- [Síntese dos resultados](docs/RESULTS_SUMMARY.md)

---

## Limitações científicas

O modelo foi desenvolvido para investigação exploratória e apresenta limitações importantes:

- A população é sintética, espacialmente fixa e homogênea.
- As interações ocorrem em uma vizinhança regular, sem mobilidade humana.
- Os parâmetros epidemiológicos são hipotéticos e não foram calibrados para uma doença específica.
- A vacinação apresenta eficácia e tempo de proteção previamente definidos.
- As estratégias utilizam os mesmos limites máximos de doses, mas podem administrar quantidades diferentes.
- O horizonte de 180 dias não corresponde necessariamente ao término de todas as epidemias.
- A análise espacial é sensível às escalas escolhidas e não demonstra, isoladamente, a presença de estruturas fractais.
- Os intervalos de confiança refletem a variabilidade entre réplicas nas condições simuladas, sem incorporar a incerteza dos parâmetros epidemiológicos.

Por essas razões, os resultados devem ser interpretados no contexto das hipóteses computacionais adotadas.

A aplicação a situações reais exigiria calibração epidemiológica, dados de contato, características populacionais e validação externa.

---

## Uso de inteligência artificial

Ferramentas de inteligência artificial foram utilizadas como apoio à estruturação do projeto, implementação e revisão do código, elaboração de testes, documentação e escrita acadêmica.

A interpretação dos resultados e a responsabilidade pela apresentação científica do trabalho permanecem com a autoria.

O registro retrospectivo e resumido das solicitações de apoio está disponível em:

**[ai_prompts_log.md](ai_prompts_log.md)**

Esse documento organiza as etapas de utilização de IA, sem constituir uma transcrição literal integral das interações.

---

## Referências principais

1. Kermack, W. O. & McKendrick, A. G. A contribution to the mathematical theory of epidemics. *Proceedings of the Royal Society A*, 115, 700–721 (1927). https://doi.org/10.1098/rspa.1927.0118

2. Keeling, M. J. & Rohani, P. *Modeling Infectious Diseases in Humans and Animals*. Princeton University Press (2008).

3. Schiff, J. L. *Cellular Automata: A Discrete View of the World*. Wiley (2007).

4. Sirakoulis, G. C., Karafyllidis, I. & Thanailakis, A. A cellular automaton model for the effects of population movement and vaccination on epidemic propagation. *Ecological Modelling*, 133, 209–223 (2000). https://doi.org/10.1016/S0304-3800(00)00294-5

5. Henao-Restrepo, A. M. et al. Efficacy and effectiveness of an rVSV-vectored vaccine in preventing Ebola virus disease: final results from the Guinea ring vaccination trial. *The Lancet*, 389, 505–518 (2017). https://doi.org/10.1016/S0140-6736(16)32621-6

6. Kretzschmar, M. E. et al. Impact of delays on effectiveness of contact tracing strategies for COVID-19: a modelling study. *The Lancet Public Health*, 5, e452–e459 (2020). https://doi.org/10.1016/S2468-2667(20)30157-2

As referências completas e a discussão correspondente encontram-se no artigo científico.

---

## Considerações finais

O simulador permite investigar, de forma controlada e reprodutível, a interação entre transmissão espacial, oportunidade da detecção e alocação de doses em uma epidemia sintética.

Os resultados evidenciam que a vacinação em anel não apresentou desempenho uniformemente superior à vacinação aleatória em todos os cenários. A vantagem relativa variou com o atraso na detecção e, em determinadas condições, com o horizonte temporal avaliado.

A principal contribuição do trabalho é oferecer uma implementação modular e verificável para estudar esses mecanismos, associando modelagem epidemiológica, autômatos celulares, experimentação Monte Carlo e análise de sensibilidade.

---

**Universidade Federal Rural de Pernambuco — UFRPE | 2026**
