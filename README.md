Clinical Copy-Paste Audit

Ferramenta para detecção de padrões de reutilização de texto (copy-paste) em evoluções clínicas, com foco em qualidade assistencial, auditoria e governança de dados.

Problema

Em sistemas hospitalares, é comum a reutilização de trechos de texto em evoluções clínicas.

Esse comportamento pode gerar:

perda de qualidade assistencial
risco clínico por informação desatualizada
dificuldade de auditoria
distorção de indicadores
risco jurídico

O problema não é apenas operacional — é de governança e confiabilidade da informação clínica.

Solução

Este projeto implementa um pipeline para análise de similaridade textual em evoluções clínicas, permitindo:

identificar padrões de copy-paste
analisar comportamento por profissional
gerar indicadores de risco
apoiar auditorias baseadas em dados
Como funciona

O fluxo do processamento segue as etapas:

Leitura da base de evoluções clínicas
Vetorização dos textos (TF-IDF)
Cálculo de similaridade (Cosine Similarity)
Consolidação dos resultados
Geração de indicadores por evolução e por profissional
Estrutura do projeto
main.py
Orquestra a execução do pipeline completo
detector.py
Responsável pelo cálculo de similaridade entre textos
batch_detector.py
Execução em lote para grandes volumes de dados
doctor_pattern_detector.py
Identificação de padrões por profissional
audit_export.py
Consolidação e exportação dos resultados
dados.csv
Dataset de exemplo (dados fictícios)
Saídas geradas
audit_base_final.csv
Base consolidada com scores de similaridade
audit_top_notes.csv
Evoluções com maior risco de reutilização
audit_top_doctors.csv
Profissionais com maior padrão de similaridade
resultado_enriquecido.csv
Base detalhada com informações adicionais
doctor_pattern_result.csv
Resultado agregado por profissional
Como executar
Criar ambiente virtual:
python -m venv .venv
Ativar o ambiente:

Windows:

.venv\Scripts\activate

Linux/Mac:

source .venv/bin/activate
Instalar dependências:
pip install -r requirements.txt
Executar o pipeline:
python main.py
Casos de uso
auditoria clínica
compliance hospitalar
melhoria da qualidade assistencial
governança de dados clínicos
suporte a áreas de qualidade e segurança
Observações
Os dados utilizados no repositório são fictícios
O projeto pode ser adaptado para integração com sistemas hospitalares (ex: Tasy)
A solução pode evoluir para execução contínua ou API
Insight

O problema central não é o copy-paste em si, mas a ausência de visibilidade sobre padrões de comportamento clínico.

Ao estruturar e medir esses padrões, torna-se possível:

direcionar auditorias com maior precisão
apoiar ações educacionais
melhorar a qualidade do registro clínico
fortalecer a governança da informação
