# Plano de implementação — etapas

O plano acompanha a arquitetura modular inspirada na organização de repositório de trabalhos anteriores, mas a implementação e as análises serão originais.

## Etapa 1 — Estrutura do repositório [CONCLUÍDA LOCALMENTE]

- [x] Criar pastas de código, testes, experimentos, figuras, artigo e documentação.
- [x] Produzir README específico, especificação científica e histórico inicial de prompts.
- [x] Preparar arquivos `.gitkeep` para que o Git versione pastas vazias.
- [ ] Publicar a estrutura em um repositório GitHub e registrar o link (requer acesso à conta).

## Etapa 2 — Núcleo do simulador Python [NÃO INICIADA]

- [ ] `src/config.py`: parâmetros, validações, cenários e sementes.
- [ ] `src/grid.py`: grade 2D, contornos e vizinhanças.
- [ ] `src/models.py`: transições SEIR e estados.
- [ ] `src/detection.py`: observação, detecção e atraso.
- [ ] `src/vaccination.py`: políticas e consumo de doses.
- [ ] `src/simulation.py`: ciclo síncrono, registros, persistência.
- [ ] `src/main.py`: entrada de linha de comando.
- [ ] `tests/`: testes unitários e de invariantes.

## Etapa 3 — Ciência computacional [NÃO INICIADA]

- [ ] `src/spatial_analysis.py`: contornos, componentes e box-counting.
- [ ] `src/metrics.py`: indicadores epidemiológicos e validações.
- [ ] `src/experiments.py`: cenários, repetições Monte Carlo, CSVs.
- [ ] `src/visualization.py`: figuras quantitativas reprodutíveis.
- [ ] Executar simulações; salvar resultados e verificar cada número.

## Etapa 4 — Artigo e entrega [NÃO INICIADA]

- [ ] Produzir manuscrito de 2 a 6 páginas no modelo solicitado.
- [ ] Incluir hipóteses, métodos, figuras, limitações e referências.
- [ ] Documentar comandos de reprodução e atualizar `ai_prompts_log.md`.
- [ ] Publicar artigo, código e dados de saída necessários no GitHub.
- [ ] Conferir prazo e registrar URL na planilha, citando as duas disciplinas nas OBS.

## Convenções

- Python 3.11+ e estrutura `src` organizada.
- `metrics.py` em vez de `statistics.py`, para evitar conflito com módulo homônimo da biblioteca padrão.
- Código-fonte em inglês, documentação e artigo em português.
- Não versionar `.venv`, `__pycache__` ou dados pessoais.
- Cada fase exige teste antes de migrar à seguinte.
