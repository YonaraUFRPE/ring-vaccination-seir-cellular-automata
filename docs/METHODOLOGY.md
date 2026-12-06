# Metodologia computacional e protocolo de reprodutibilidade

**Projeto:** Detecção tardia e inversão de desempenho entre vacinação em anel e aleatória em um modelo SEIR espacial  
**Instituição:** Universidade Federal Rural de Pernambuco (UFRPE)  
**Repositório:** [YonaraUFRPE/ring-vaccination-seir-cellular-automata](https://github.com/YonaraUFRPE/ring-vaccination-seir-cellular-automata)  
**Natureza do estudo:** simulação estocástica com população sintética e parâmetros hipotéticos, sem calibração epidemiológica para uma doença específica.

> **Finalidade deste documento.** Registrar as hipóteses, as regras computacionais, o delineamento experimental, os indicadores e os procedimentos necessários para compreender e reproduzir os resultados. O protocolo aqui descrito corresponde à rodada completa de **360 simulações** e à análise de sensibilidade subsequente. Este arquivo complementa [`PROJECT_SPEC.md`](PROJECT_SPEC.md), que preserva o planejamento inicial.

## 1. Objetivo e questão de pesquisa

Investigar como o intervalo entre o início da infecciosidade e a detecção de um caso modifica o desempenho relativo da **vacinação em anel**, guiada pela localização de casos identificados, e da **vacinação aleatória**, sob os mesmos limites máximos de doses. O experimento avalia infecções acumuladas até o dia 180, evolução temporal, consumo de doses, extinção observada e propriedades geométricas das regiões com infecção ativa.

A hipótese é **condicional**: quando a detecção é precoce, a alocação espacial pode concentrar a proteção próxima às cadeias de transmissão; detecções tardias podem comprometer esse benefício. O desenho não pretende representar diretamente um programa real de vacinação.

## 2. Formalização do autômato celular SEIR

### 2.1 Domínio espacial e estados

- Grade bidimensional **80 × 80**; uma pessoa fixa por célula (**6.400 indivíduos**).
- **Vizinhança de Moore:** até oito vizinhos adjacentes, incluindo diagonais.
- **Contorno periódico (toroidal):** vizinhos das bordas são definidos pelo retorno à borda oposta.
- **Tempo discreto:** um passo corresponde a **um dia**; as transições epidemiológicas são síncronas.
- Estados mutuamente exclusivos: `S` (suscetível), `E` (exposto, ainda não infeccioso), `I` (infeccioso) e `R` (recuperado).
- Condição inicial: **8 infecciosos em agrupamento central**; os demais indivíduos começam suscetíveis; `E₀ = R₀ = 0`.

Os atributos de detecção e vacinação são armazenados **separadamente** do estado SEIR. A vacinação não altera retroativamente uma infecção já adquirida.

### 2.2 Probabilidades de transição

Se uma célula suscetível possui `k_I` vizinhos infecciosos no início de um dia, sua probabilidade de passar de `S` para `E`, na ausência de proteção ativa, é

$$
P(S\to E\mid k_I)=1-(1-\beta)^{k_I},\qquad\beta=0{,}12.
$$

As demais transições possíveis são

$$
P(E\to I)=\sigma=\frac13,\qquad
P(I\to R)=\gamma=\frac17.
$$

Sob transições geométricas diárias, os tempos médios correspondem a **3 dias de latência** e **7 dias no estado infeccioso**. Não há reinfecção, natalidade, mortalidade, importação de casos nem mobilidade. As probabilidades são fixas durante o experimento e **não derivam de ajuste a dados clínicos**.

As alterações biológicas são decididas a partir dos estados existentes no início do passo: um indivíduo recém-exposto não se torna infeccioso na mesma atualização e um recém-infeccioso não se recupera imediatamente.

### 2.3 Detecção: conhecimento observável versus estado verdadeiro

A data de ingresso em `I` é registrada para cada indivíduo. A identificação de um caso fica elegível somente após um atraso `d` contado desde essa data, **desde que o indivíduo ainda esteja infeccioso**. Após a elegibilidade, a probabilidade de detecção é `q = 1,0` no cenário-base. Uma infecção que terminou antes de se tornar elegível não é retroativamente reconhecida.

A detecção **não aciona isolamento automático**. O modelo distingue os casos infecciosos existentes dos casos efetivamente identificados; decisões vacinais não podem usar informação privilegiada sobre pessoas em `E` ou `I` ainda não detectadas.

## 3. Políticas de vacinação

Os três braços do experimento são `none` (controle sem vacinação), `random` (aleatória) e `ring` (em anel). As duas campanhas ativas só começam **após a primeira detecção** e compartilham limites máximos de **40 doses/dia** e **640 doses acumuladas**.

- **Aleatória (`random`):** seleciona pessoas elegíveis de forma aleatória, sem consultar seu estado SEIR verdadeiro.
- **Em anel (`ring`):** prioriza pessoas elegíveis localizadas no entorno de **raio de duas células** dos casos detectados, segundo a geometria da grade.
- **Sem vacinação (`none`):** mantém a dinâmica infecciosa sem doses, servindo de referência descritiva.

Uma dose não é administrada mais de uma vez à mesma pessoa. Indivíduos expostos ou infecciosos não conhecidos como tais podem receber doses, mas essa administração **não reverte** o estado epidemiológico. Doses que não encontram candidatos no anel **não são redistribuídas aleatoriamente para fora dele** (`ring_fallback_random = False`). Assim, os **tetos** de doses são iguais, mas as **quantidades realmente administradas** podem divergir entre políticas.

A proteção, quando aplicável, começa **7 dias após a dose** e reduz em **85%** a probabilidade futura de exposição de quem permanece suscetível. Para uma pessoa vacinada no instante `t_V`, uma forma da regra é

$$
P_V(S\to E\mid k_I,t)
=\bigl[1-\eta\,\mathbf{1}(t\ge t_V+\ell)\bigr]
 \bigl[1-(1-\beta)^{k_I}\bigr],
\quad\eta=0{,}85,\quad\ell=7.
$$

O fator `η` modela **redução proporcional da suscetibilidade**, não imunização esterilizante garantida nem eficácia clínica observada.

## 4. Cenários, parâmetros e aleatoriedade

| Componente | Configuração principal | Interpretação |
|---|---|---|
| População | 80 × 80 = **6.400** | Indivíduos fixos em grade toroidal |
| Contatos | Moore, **8 vizinhos** | Transmissão local |
| Transmissão | `beta = 0.12` | Probabilidade por vizinho infeccioso/dia |
| Latência | `sigma = 1/3` | Probabilidade diária de `E → I` |
| Recuperação | `gamma = 1/7` | Probabilidade diária de `I → R` |
| Casos iniciais | **8 em agrupamento central** | Sem expostos iniciais |
| Atraso de detecção | `0`, `2`, `5`, `8` dias | Contado desde a entrada em `I` |
| Probabilidade de detecção | `1.0` após elegibilidade | Não implica detectar casos já recuperados |
| Estratégias | `none`, `random`, `ring` | Três políticas por atraso |
| Campanha | **40 doses/dia**, **640 doses** no máximo | Mesmo teto para políticas ativas |
| Proteção | Eficácia **0.85**, espera **7 dias** | Redução futura da suscetibilidade |
| Anel | Raio **2 células** | Sem distribuição fora do anel de doses ociosas |
| Horizonte | **180 dias**, com observação do dia 0 | Não assegura extinção em todos os cenários |
| Replicações | **30** por cenário | `3 × 4 × 30 = 360` execuções |

A geração de sementes prevista em `src/config.py` é

```python
seed_r = 20261206 + 1009 * r  # r = 0, 1, ..., 29
```

A mesma semente de réplica é reutilizada entre estratégias e atrasos, permitindo contrastes pareados; componentes estocásticos usam fluxos específicos no simulador. O reuso das sementes **não** significa que todos os eventos subsequentes sejam idênticos quando a política muda.

**Nota sobre o controle:** como o atraso só influencia decisões dependentes da detecção e não há vacinação no braço `none`, as mesmas 30 trajetórias do controle se repetem nos quatro atrasos. Esses registros **não constituem 120 trajetórias independentes**.

## 5. Indicadores epidemiológicos e estatísticos

### 5.1 Desfechos

O indicador primário é `cumulative_infections`, número de indivíduos que já foram infectados até o dia `t` (incluindo os 8 casos iniciais). Na população fechada usada aqui,

$$
C(t)=N-S(t),\qquad A(t)=\frac{C(t)}{N},\quad N=6400,
$$

em que `A(t)` é a taxa de ataque acumulada. Também são registrados:

- `peak_infectious` e `peak_day`: maior número de indivíduos em `I` **observado até o dia 180** e dia correspondente; não necessariamente o pico global caso a epidemia ainda esteja crescendo;
- `active_cases_at_end = E(180) + I(180)`;
- `extinction_day`: primeiro dia de ausência conjunta de indivíduos em `E` e `I`, quando ocorrido no horizonte;
- `doses_administered`, `dose_utilization`, `total_detected` e outras métricas de acompanhamento.

### 5.2 Comparação pareada

Para réplica `r`, atraso `d` e instante `t`, define-se

$$
\Delta_{r,d}(t)=C^{\mathrm{anel}}_{r,d}(t)-C^{\mathrm{aleat}}_{r,d}(t),
\quad\overline{\Delta}_d(t)=\frac{1}{30}\sum_{r=1}^{30}\Delta_{r,d}(t).
$$

**Sinal:** diferença negativa favorece a vacinação em anel; positiva favorece a aleatória. Os intervalos bilaterais condicionais de 95% usam a distribuição *t* de Student com 29 graus de liberdade:

$$
\overline{\Delta}_d(t)\ \pm\ t_{0{,}975;29}\,
\frac{s_{\Delta,d}(t)}{\sqrt{30}}.
$$

Os intervalos refletem a variabilidade entre sementes **sob parâmetros fixos**. Não incorporam incerteza paramétrica, não controlam automaticamente comparações múltiplas e podem ser frágeis quando os dados são muito assimétricos.

## 6. Análise espacial por contagem de caixas

As máscaras espaciais avaliadas correspondem à região com atividade epidemiológica (`E ∪ I`) e à sua fronteira operacional. Para caixas de lado `ε`, registra-se `N(ε)`, quantidade de caixas que intersectam a máscara, e ajusta-se

$$
\log N(\varepsilon)\approx a+\widehat D_B\log(1/\varepsilon).
$$

O conjunto original é `ε ∈ {2, 4, 5, 8, 10, 16, 20}` células. O ajuste é classificado como aceitável (`fit_status = ok`) quando há **pelo menos quatro escalas válidas**, `0 ≤ D̂_B ≤ 2` e `R² ≥ 0,95`; padrões vazios, contagens constantes ou ajustes fracos não são aceitos como estimativas informativas.

As medições espaciais foram registradas nos dias **0, 5, 10, 15, 20, 30, 45, 60, 90, 120 e 180**, para as duas máscaras. A interpretação é **exploratória e de escala finita**, sem afirmar que os padrões são fractais. A origem fixa da grade de caixas e a dependência entre medições repetidas de uma mesma réplica restringem a inferência.

## 7. Análises complementares de sensibilidade

As análises foram feitas **sem repetir as 360 simulações**:

1. **Horizonte temporal:** diferenças pareadas recalculadas dos dados diários em `t = 90, 120, 150, 180`; o procedimento investiga a estabilidade da conclusão **dentro** do horizonte disponível, não projeta além do dia 180.
2. **Escalas espaciais:** a regressão de contagem de caixas foi refeita com os conjuntos `menores = {2,4,5,8,10}`, `original = {2,4,5,8,10,16,20}` e `maiores = {5,8,10,16,20}`, usando **as contagens já salvas**, sem alterar imagens ou origens de encaixe.

## 8. Implementação e reprodução local

O código foi organizado em módulos Python sob `src/`, incluindo `config.py`, `grid.py`, `models.py`, `detection.py`, `vaccination.py`, `simulation.py`, `spatial.py`, `statistics.py`, `experiments.py`, `visualization.py`, `sensitivity.py` e `main.py`. As bibliotecas centrais são **NumPy**, **SciPy**, **pandas** e **Matplotlib**; **pytest** é usado para testes. Para versões e dependências efetivamente instaladas, consulte o arquivo [`../requirements.txt`](../requirements.txt). O artigo recomenda Python 3.11 ou superior.

Na raiz do repositório, em **PowerShell (Windows)**:

```powershell
# Preparar o ambiente, caso ainda nao exista:
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Testar o codigo sem gerar os resultados definitivos:
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m src.main --mode smoke

# Reproduzir as 360 simulacoes e as figuras principais:
.\.venv\Scripts\python.exe -m src.main --mode all

# Reproduzir as analises complementares a partir dos CSVs:
.\.venv\Scripts\python.exe -m src.sensitivity
```

**Importante:** `smoke` grava resultados em `experiments/smoke_test/` e figuras em `figures/smoke_test/`; esses dados são **apenas de integração e não devem ser usados no artigo**. Já `all` produz os resultados completos. O número **639 testes aprovados** corresponde à execução local informada durante o desenvolvimento, não a uma garantia de aprovação em qualquer ambiente futuro.

### 8.1 Arquivos de saída e rastreabilidade

| Pasta | Arquivos | Finalidade |
|---|---|---|
| `experiments/results/` | `simulation_runs.csv` | Uma linha por simulação; sementes, política, parâmetros e desfechos |
| `experiments/results/` | `daily_trajectories.csv` | Estados e eventos diários de todas as execuções |
| `experiments/results/` | `spatial_measurements.csv` | Contagens de caixas e diagnósticos por snapshot |
| `experiments/summaries/` | `scenario_summary.csv` | Médias, desvios e IC95% por cenário |
| `experiments/summaries/` | `paired_strategies.csv` | Contrastes pareados `ring − random` |
| `experiments/summaries/` | `daily_summary.csv` | Séries médias diárias e intervalos |
| `experiments/summaries/` | `spatial_summary.csv` | Resumo da qualidade das estimativas espaciais |
| `experiments/sensitivity/` | `temporal_summary.csv`, `temporal_paired.csv` | Horizonte de 90, 120, 150 e 180 dias |
| `experiments/sensitivity/` | `spatial_scale_summary.csv`, `spatial_scale_agreement.csv` | Sensibilidade às escalas do box-counting |
| `figures/` | `01_...` a `07_...` em PNG e PDF | Figuras consolidadas do experimento |

Veja os achados consolidados em [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) e o texto do artigo em [`../article/`](../article/). A presença dos CSVs no GitHub dependerá de terem sido efetivamente adicionados ao controle de versão; sua geração local é reproduzível pelos comandos acima.

## 9. Verificação de integridade e limitações

Na auditoria dos arquivos completos, foram confirmados **360 registros individuais**, **65.160 linhas de trajetória diária** (`360 × 181`) e **7.920 medições espaciais** (`360 × 11 × 2`); também foram verificadas a conservação da população, a ausência de combinações cenário/réplica duplicadas e a coerência dos contrastes pareados.

Estas verificações são de **consistência computacional**, não de validação externa. O modelo ignora mobilidade, heterogeneidade de contatos, imunidade prévia, resposta comportamental, subnotificação complexa, perdas logísticas e mudanças temporais dos parâmetros. As duas políticas compartilham um **teto**, não um consumo necessariamente igual de doses. Muitos surtos ainda possuem casos ativos no dia 180. As estimativas espaciais são sensíveis às escalas e não demonstram fractalidade.

**Interpretação permitida:** comparação mecanística de políticas sob hipóteses explícitas. **Interpretação não permitida:** eficácia vacinal clínica, previsão para uma população real, taxa de infecção observada em campo ou recomendação operacional direta.

## 10. Fundamentação

- Keeling, M. J. & Rohani, P. *Modeling Infectious Diseases in Humans and Animals*. Princeton University Press (2008). https://doi.org/10.1515/9781400841035
- Schiff, J. L. *Cellular Automata: A Discrete View of the World*. Wiley (2007). https://doi.org/10.1002/9781118032381
- Sirakoulis, G. C., Karafyllidis, I. & Thanailakis, A. A cellular automaton model for the effects of population movement and vaccination on epidemic propagation. *Ecological Modelling* **133**, 209–223 (2000). https://doi.org/10.1016/S0304-3800(00)00294-5

Para a bibliografia detalhada e as exigências acadêmicas, consulte [`REFERENCES.md`](REFERENCES.md).
