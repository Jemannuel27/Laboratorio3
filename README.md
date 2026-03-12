Transformer Decoder
Implementação dos blocos matemáticos centrais do Decoder de um Transformer, baseado no artigo original "Attention Is All You Need" (Vaswani et al., 2017). Desenvolvido como laboratório da disciplina Tópicos em Inteligência Artificial – 2026.1 (iCEV).

🚀 Como executar o projeto
1. Criar ambiente virtual
python3 -m venv venv
2. Ativar ambiente virtual
source venv/bin/activate
3. Instalar dependências
pip install numpy
4. Executar o projeto
python main.py

📁 Estrutura do projeto
├── main.py              # Ponto de entrada — executa as três tarefas em sequência
├── mascara.py           # Tarefa 1: máscara causal (Look-Ahead Mask)
├── cross_attention.py   # Tarefa 2: ponte Encoder-Decoder (Cross-Attention)
├── inferencia.py        # Tarefa 3: loop de geração auto-regressiva
├── requirements.txt     # Dependências do projeto
└── README.md            # Este arquivo

🧠 O que cada arquivo faz
mascara.py — cria a máscara causal que impede o Decoder de olhar para tokens futuros durante o treinamento, preenchendo o triângulo superior da matriz de scores com -inf antes do softmax.

cross_attention.py — implementa o mecanismo de Cross-Attention, onde o Decoder usa o que já gerou como Query e a saída do Encoder como Key e Value, permitindo que cada token gerado consulte toda a frase original.

inferencia.py — simula o loop auto-regressivo de geração: a cada passo, o modelo recebe a sequência atual, gera uma distribuição de probabilidades sobre o vocabulário, seleciona o token de maior probabilidade e o adiciona à sequência até gerar o token <EOS>.

main.py — importa as funções dos três arquivos e executa as tarefas em sequência, exibindo os resultados de cada etapa.

📋 Dependência
numpy

📝 Nota sobre uso de IA
Criação deste README.md — estruturação da documentação e formatação
Estilo do main.py — organização visual da saída com separadores e formatação dos prints
Entendimento das funções utilizadas — compreensão de funções como np.triu, np.full, np.argmax e np.random.randn
Entendimento das fórmulas — esclarecimentos sobre Scaled Dot-Product Attention, aplicação da máscara causal e softmax numericamente estável
