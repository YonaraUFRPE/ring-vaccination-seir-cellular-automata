# Vacinação em Anel versus Vacinação Aleatória

**Efeito do Atraso na Detecção sobre a Contenção de Epidemias em um Modelo SEIR com Autômatos Celulares**

> **Status: etapa 1 — estrutura do repositório criada.** O simulador, os experimentos e o artigo científico ainda serão desenvolvidos. Nenhum resultado numérico foi produzido nesta etapa.

Projeto acadêmico destinado a uma **entrega única** nas disciplinas de **Epidemiologia** e **Fundamentos de Autômatos Celulares** — UFRPE, semestre **2026.2**.

## Objetivo

Comparar estratégias de **vacinação em anel** (priorização de suscetíveis próximos de casos detectados) e **vacinação aleatória** em uma população sintética, avaliando como o **atraso na detecção** modifica a transmissão e a estrutura espacial de uma epidemia simulada.

O trabalho combinará um modelo epidemiológico **SEIR** em tempo discreto, um **autômato celular bidimensional** de atualização síncrona e uma análise quantitativa de **dimensão por contagem de caixas (box-counting/Kolmogorov)**.

**Pergunta de pesquisa:** em quais condições de atraso na detecção a vacinação em anel apresenta desempenho diferente da vacinação aleatória quando ambas dispõem do mesmo orçamento de doses?

## Organização do repositório

```text
ring-vaccination-seir-cellular-automata/
├── README.md                     # Apresentação, escopo e status
├── ai_prompts_log.md            # Registro progressivo dos prompts realmente usados
├── requirements.txt             # Bibliotecas planejadas para a implementação
├── .gitignore                   # Arquivos locais que não devem ser publicados
├── src/                         # Implementação Python (etapa 2)
│   ├── main.py                  # CLI e modos de execução (planejado)
│   ├── config.py                # Parâmetros e cenários (planejado)
│   ├── grid.py                  # Grade e vizinhanças (planejado)
│   ├── models.py                # Transições SEIR (planejado)
│   ├── detection.py             # Observação e atraso de detecção (planejado)
│   ├── vaccination.py           # Políticas em anel/aleatória (planejado)
│   ├── simulation.py            # Motor de simulação síncrona (planejado)
│   ├── spatial_analysis.py      # Box-counting e agrupamentos (planejado)
│   ├── metrics.py               # Métricas epidemiológicas (planejado)
│   ├── experiments.py           # Execução de cenários e réplicas (planejado)
│   └── visualization.py         # Mapas e gráficos (planejado)
├── tests/                       # Testes automatizados (etapa 2)
├── experiments/
│   ├── results/                 # Dados brutos das simulações em CSV
│   └── summaries/               # Resumos estatísticos e comparações
├── figures/                     # Figuras geradas a partir dos experimentos
├── article/
│   └── latex/                   # Fonte do artigo Scientific Reports (etapa 4)
└── docs/
    ├── PROJECT_SPEC.md          # Especificação e decisões metodológicas
    ├── ROADMAP.md               # Sequência de desenvolvimento e validação
    └── REFERENCES.md            # Fontes bibliográficas e exigências da disciplina
```

**Observação:** na etapa 1, os arquivos Python acima são **planejados**, e ainda não existem. As pastas vazias são preservadas no Git por arquivos `.gitkeep`.

## Modelo previsto

Cada posição da grade representa uma pessoa em um dos estados epidemiológicos `S` (suscetível), `E` (exposto), `I` (infeccioso) e `R` (recuperado). O estado de **vacinação** será representado por variáveis adicionais, não por uma transição que apague estados `E` ou `I` já existentes.

Para uma célula suscetível com `k_I` vizinhos infecciosos e probabilidade de transmissão por contato `beta` em cada passo, o risco de exposição no cenário-base será

$$P(S\to E) = 1-(1-\beta)^{k_I}.$$

As transições `E -> I` e `I -> R` terão probabilidades `sigma` e `gamma` por passo. Vacinação, detecção e estimativa de dimensão espacial serão implementadas e verificadas separadamente.

**Importante:** as taxas ainda serão escolhidas e documentadas. Nenhuma doença específica nem calibração clínica é reivindicada por enquanto.

## Experimentos previstos

1. **Controle:** epidemia simulada sem vacinação.
2. **Vacinação aleatória:** seleção sem informação do estado real de infecção dos elegíveis.
3. **Vacinação em anel:** priorização de indivíduos próximos aos casos efetivamente detectados.
4. **Atraso de detecção:** diferentes tempos entre o início da infecciosidade e o reconhecimento de um caso.
5. **Análise espacial:** dimensão box-counting das fronteiras/regiões de atividade epidêmica, condicionada à presença de padrões mensuráveis.

Os braços serão comparados com **limite de doses equivalente** e repetições estocásticas independentes. Veja [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md).

## Como executar (após a etapa de implementação)

O comando final será documentado e testado quando `src/main.py` existir. **Ainda não há simulação executável nesta versão.**

Ambiente Python sugerido: **3.11+**. Bibliotecas previstas em [`requirements.txt`](requirements.txt).

## Critérios de entrega

- Artigo científico de **2 a 6 páginas** no modelo **Nature Scientific Reports** ou **Science**.
- Código-fonte executável, testes e instruções de reprodução no GitHub.
- Aplicação real de uma **dimensão de similaridade** do capítulo 1 do material indicado para Autômatos Celulares.
- Fundamentação epidemiológica nos capítulos **1 e 2** de Keeling & Rohani.
- Registro dos prompts de IA efetivamente usados em [`ai_prompts_log.md`](ai_prompts_log.md).
- Link do GitHub registrado na planilha de entrega, informando nas **OBS** que vale para as duas disciplinas.
- Prazo informado pelo docente: **28/12/2026, 23:59:59**.

## Referências principais

- Keeling, M. J.; Rohani, P. *Modeling Infectious Diseases in Humans and Animals*. Princeton University Press, 2008. Capítulos 1 e 2.
- Schiff, J. L. *Cellular Automata: A Discrete View of the World*. Wiley, 2007. Capítulo 1, especialmente seções 1.5 e 1.5.1.

Consulte [docs/REFERENCES.md](docs/REFERENCES.md) para detalhes. Este projeto não reutiliza o texto nem o código do trabalho de referência apresentado pela turma anterior.
