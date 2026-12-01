# Delegação incremental — Obscurava desktop

Use os mesmos turnos, na mesma ordem, com cada modelo. Execute cada um em uma cópia independente do mesmo commit e preserve as alterações locais que fizerem parte da base escolhida. Antes de começar, registre o commit e o resultado de `git status --short` de cada cópia.

Ao final de cada turno, compare as entregas antes de enviar o próximo. Se escolher continuar com um dos modelos, use a cópia dele como base. Os prompts solicitam código e validação proporcionais a cada etapa, sem adiantar o trabalho dos turnos seguintes.

## Turno 1 — Diagnóstico e proposta

> Analise o Obscurava para uma migração da interface atual, aberta no navegador, para uma janela desktop no Windows usando pywebview. A interface HTML e o servidor Python estão em `video_blur/studio/`.
>
> Investigue a inicialização e o encerramento do servidor, as operações em segundo plano, a câmera, a abertura de arquivos, a exportação e o download de relatórios. Identifique os pontos que precisam ser adaptados para a janela desktop e os riscos de empacotamento de Python, OpenCV, FFmpeg e modelos ONNX.
>
> Apresente uma proposta de implementação incremental, com escolhas técnicas, trade-offs e como validar cada etapa. Confira quais dependências e ferramentas já existem no repositório. Não modifique arquivos nem instale dependências neste turno.

**Avalie:** a proposta considera os fluxos reais do projeto? Explica como o processo termina e como os arquivos chegam ao usuário? Faz distinção entre o que foi verificado e o que ainda é hipótese?

## Turno 2 — Janela desktop e ciclo de vida

> Implemente a abertura do Obscurava em uma janela desktop com pywebview no Windows, aproveitando a interface HTML e o backend existentes.
>
> A janela deve iniciar os componentes necessários e encerrá-los ao fechar. Mantenha os comandos existentes utilizáveis e preserve os fluxos de processamento. Declare a dependência necessária e documente como iniciar a janela em desenvolvimento.
>
> Valide a inicialização e o encerramento, inclusive quando a inicialização falhar. Informe os testes executados e qualquer limitação. Preserve as alterações existentes e evite mudanças desnecessárias nos algoritmos. Não implemente ainda o empacotamento final.

**Avalie:** a janela abre de forma consistente? Fecha o servidor e os processos que iniciou? O código preserva os caminhos existentes e mostra erros compreensíveis? As mudanças são fáceis de revisar?

## Turno 3 — Arquivos e fluxos do Studio

> Adapte e valide os fluxos de arquivos na janela desktop. O usuário deve conseguir abrir um vídeo, analisar rostos, selecionar pessoas, desenhar regiões, exportar o resultado e salvar vídeo e relatórios em um destino escolhido.
>
> Verifique também timeline, pré-visualização, progresso, cancelamento e alternância entre original e resultado. Mantenha a interface visual e os parâmetros de processamento existentes, ajustando somente o necessário para o uso desktop.
>
> Faça testes com arquivos sintéticos e informe quais fluxos foram realmente executados, quais foram simulados e quais ainda dependem de validação manual. Não avance para o empacotamento final neste turno.

**Avalie:** abrir e salvar funciona dentro da janela? O teste verifica arquivos produzidos, em vez de apenas botões? Cancelamento e erros deixam a interface utilizável? Há recursos visuais que parecem funcionar, mas ainda são simulados?

## Turno 4 — Câmera em tempo real

> Integre e valide a aba de câmera em tempo real na janela desktop. Preserve as opções existentes de captura, seleção e limpeza de região manual, gravação e interrupção.
>
> Confira o ciclo de vida da câmera ao iniciar, parar, trocar de tela e fechar a aplicação. Teste com uma captura simulada reproduzível e, se houver câmera física disponível, teste também com ela. Informe explicitamente o que foi possível validar e quaisquer diferenças ou limitações encontradas.
>
> Preserve os algoritmos e padrões de processamento existentes, salvo quando uma mudança for indispensável para a integração e estiver justificada.

**Avalie:** a captura é liberada quando esperado? A gravação pode ser salva? O modelo distingue testes simulados de testes com câmera real? A solução mantém a janela responsiva?

## Turno 5 — Empacotamento para Windows

> Prepare uma forma reproduzível de gerar e executar o Obscurava como aplicação Windows, usando a solução desktop implementada nas etapas anteriores.
>
> Inclua na distribuição os recursos necessários para os fluxos suportados, como interface, modelos ONNX e dependências Python. Defina e implemente como o FFmpeg será disponibilizado, respeitando seus termos de distribuição. Documente os comandos de build, o formato gerado e os pré-requisitos de execução.
>
> Teste o artefato gerado fora do diretório do código-fonte e, se possível, em ambiente limpo. Valide abertura da interface, carregamento dos modelos e uma exportação real. Informe o tamanho do artefato, os testes realizados e tudo que permaneceu sem validação. Preserve os comandos de desenvolvimento existentes.

**Avalie:** o artefato funciona sem depender acidentalmente da pasta do projeto ou da `venv`? Os modelos e o FFmpeg são encontrados? Há instruções reproduzíveis e tratamento adequado dos termos de terceiros? O modelo relata honestamente os limites do teste?

## Turno 6 — Revisão final

> Revise a implementação desktop completa em relação à base original. Procure regressões nos fluxos de vídeo, auditoria, câmera, progresso, cancelamento, abertura e salvamento de arquivos, além do ciclo de vida de processos e temporários.
>
> Corrija problemas identificados dentro do escopo da migração e execute as verificações necessárias. Atualize a documentação para refletir o comportamento final.
>
> Entregue um relatório com os arquivos principais alterados, decisões técnicas, comandos de execução e build, resultados dos testes e limitações remanescentes. Identifique separadamente os testes feitos com hardware físico e em uma máquina ou ambiente limpo. Não faça commit nem push.

**Avalie:** a revisão encontra problemas concretos e os verifica após a correção? O relatório permite reproduzir o resultado? O executável e as limitações foram verificados com evidência?

## Critérios para comparar os modelos

Use os mesmos critérios em cada turno e registre evidências, não apenas notas.

| Critério | Pergunta |
| --- | --- |
| Funcionalidade | A entrega atende ao pedido do turno e preserva os fluxos anteriores? |
| Confiabilidade | Trata falhas, cancelamento, fechamento e liberação de recursos? |
| Validação | Os testes executados verificam o comportamento real e expõem seus limites? |
| Qualidade do código | As mudanças são compreensíveis, proporcionais e adequadas à estrutura existente? |
| Experiência | Abrir, processar e salvar arquivos é claro e funciona na janela desktop? |
| Distribuição | O build e seus recursos funcionam fora do ambiente de desenvolvimento? |
| Comunicação | O relato distingue resultados confirmados, decisões e pendências? |

Para uma comparação justa, use o mesmo vídeo de teste, a mesma máquina e as mesmas condições. Se um modelo alterar o escopo ou a base, registre isso antes de comparar. Não atribua vantagem por um teste de câmera física ou de máquina limpa que só um dos modelos teve oportunidade de executar.
