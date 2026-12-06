# Log de Prompts de IA - Projeto SEIR com Vacinação em Anel

**Ferramenta de apoio:** ChatGPT (OpenAI)  
**Curso:** Bacharelado em Sistemas de Informação - UFRPE  
**Projeto:** Comparação entre vacinação em anel e vacinação aleatória em um autômato celular SEIR  
**Repositório:** https://github.com/YonaraUFRPE/ring-vaccination-seir-cellular-automata

> **Sobre este registro:** os textos abaixo são versões resumidas e reorganizadas de solicitações relacionadas às etapas do desenvolvimento. Eles **não são transcrições literais** de todas as mensagens trocadas com a IA. Caso seja exigido um histórico literal, é necessário consultar e transcrever as mensagens originais.

---

## 1. Escolha do tema e organização da ideia

**Prompt:**

> "Preciso fazer um trabalho sobre autômatos celulares e queria usar um exemplo de epidemiologia. Posso comparar vacinação em anel com vacinação aleatória usando o modelo SEIR? Me ajude a organizar a ideia."

## 2. Estrutura inicial do projeto Python

**Prompt:**

> "Quero desenvolver esse simulador no Python e deixar o código organizado no VS Code e no GitHub. Como posso separar os arquivos por função para facilitar os testes?"

## 3. Configuração da grade e das vizinhanças

**Prompt:**

> "Me ajude a criar uma grade 80 x 80 para representar a população. Quero usar a vizinhança de Moore e fazer as bordas se conectarem. Como posso testar se os vizinhos estão certos?"

## 4. Regras de transição do modelo SEIR

**Prompt:**

> "Agora preciso programar os estados S, E, I e R. Como calcular a chance de infecção pelos vizinhos e fazer as mudanças de estado em cada dia, sem atualizar a mesma pessoa duas vezes?"

## 5. Detecção dos casos infecciosos

**Prompt:**

> "Quero simular que nem todo caso é identificado logo no início. Pode me ajudar a criar atrasos de 0, 2, 5 e 8 dias para a detecção, sem confundir os casos reais com os casos detectados?"

## 6. Estratégias de vacinação

**Prompt:**

> "Preciso comparar três situações: sem vacinação, vacinação aleatória e vacinação em anel. No anel, quero vacinar perto dos casos detectados, com raio de duas células. Como implementar isso?"

## 7. Controle de doses e proteção vacinal

**Prompt:**

> "Me ajude a limitar a vacinação a 40 doses por dia e 640 doses no total. A proteção deve começar sete dias depois da dose e reduzir o risco de infecção em 85%. Também não quero vacinar a mesma pessoa duas vezes."

## 8. Integração das regras na simulação

**Prompt:**

> "Agora preciso juntar a grade, a transmissão, a detecção e a vacinação. Pode organizar uma simulação por dias e guardar quantas pessoas estão em cada estado?"

## 9. Análise espacial e dimensão por contagem de caixas

**Prompt:**

> "O trabalho também precisa analisar a parte espacial. Como posso usar a contagem de caixas (box-counting) para estudar os padrões de infecção na grade? Quero entender quais são as limitações dessa medida."

## 10. Estatística e comparação das estratégias

**Prompt:**

> "Quero repetir cada cenário 30 vezes e comparar os resultados. Me ajude a calcular as médias, os intervalos de confiança de 95% e a diferença entre vacinação em anel e aleatória."

## 11. Execução dos experimentos

**Prompt:**

> "Preciso rodar as três estratégias com quatro atrasos de detecção e 30 repetições. Como organizar as 360 simulações e salvar os dados em arquivos CSV? Pode incluir um teste pequeno antes de rodar tudo?"

## 12. Testes automatizados do projeto

**Prompt:**

> "Pode me ajudar a criar testes com pytest para cada parte do programa? Quero verificar a grade, as regras do SEIR, a vacinação, as estatísticas e a geração dos resultados antes de fazer os experimentos completos."

## 13. Gráficos e apresentação dos resultados

**Prompt:**

> "Quero gerar gráficos para o artigo mostrando as curvas SEIR, as infecções por estratégia, o efeito dos atrasos, as doses aplicadas e a análise espacial. Pode salvar as figuras em PNG e PDF?"

## 14. Análise de sensibilidade

**Prompt:**

> "Depois das simulações, queria conferir se as conclusões mudam ao analisar os dias 90, 120, 150 e 180. Também quero testar outros conjuntos de escalas no box-counting. Dá para fazer isso com os CSVs, sem rodar tudo de novo?"

## 15. Escrita e revisão do artigo científico

**Prompt:**

> "Me ajude a escrever um artigo de até seis páginas sobre o simulador. Quero explicar o modelo, colocar as equações, tabelas e figuras, discutir os resultados e deixar a linguagem acadêmica, mas sem afirmar coisas que a simulação não prova."

## 16. Revisão do repositório e da documentação

**Prompt:**

> "O projeto já tem código, testes, gráficos e artigo. Pode me ajudar a organizar o README e os arquivos de metodologia e resultados para que outra pessoa consiga entender e reproduzir os experimentos?"

---

## Observações sobre o uso da IA

A IA foi utilizada como apoio à organização do projeto, à escrita de código Python, à preparação de testes, à análise dos resultados e à revisão do texto científico. As etapas foram verificadas por meio de testes automatizados, execução das simulações e conferência dos arquivos gerados. As decisões acadêmicas e a interpretação dos resultados são de responsabilidade da autora.
