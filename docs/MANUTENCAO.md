# Manutenção conservadora da V2

A referência é o commit `ccf2d5c5f4974c815766547f6d51b3dc78073852`. A candidata é a árvore de trabalho derivada dele. O JSON do benchmark registra o SHA base e uma impressão digital dos arquivos Python e do `pyproject.toml` de cada versão.

As mudanças de produção se limitam a três extrações na preparação do trabalho e à documentação de recursos.

| Arquivo | Mudança |
| --- | --- |
| `video_blur/video.py` | O cálculo dos limites inclusivos de leitura e escrita fica em um helper privado, chamado uma vez por execução. |
| `video_blur/chunks.py` | A preparação dos dados enviados aos workers fica separada da execução e da concatenação. |
| `video_blur/gui/app.py` | A combinação das janelas do blur seletivo fica separada do callback que inicia o processamento. |
| `encoding.py`, `media.py`, `audit/scan.py` | Docstrings descrevem a responsabilidade do chamador sobre o processo FFmpeg, a leitura de vídeo e a ordem da auditoria. |
| `pyproject.toml`, `licenses/` | O wheel leva os termos dos dois modelos distribuídos. |

Os loops por frame e por rosto seguem o código da V2. Os scripts legados e os entry points usam os mesmos destinos. As dependências de execução e os pesos ONNX têm as mesmas versões e hashes.

## Reproduzir

Use um ambiente com as dependências do projeto, FFmpeg e FFprobe no `PATH`, além de uma sessão com Tkinter disponível. Execute da raiz do repositório e escolha um diretório novo em `build/` para cada rodada.

```powershell
python -X utf8 tools/characterize.py --compare build/characterization-01
python -X utf8 tools/benchmark.py --artifact build/benchmark-01 --reference-only
python -X utf8 tools/benchmark.py --artifact build/comparison-01
```

Para coletar CPU e memória, instale `psutil` no ambiente de desenvolvimento e acrescente `--resources` à comparação. Essa opção amostra a árvore de processos a cada 25 ms durante o aquecimento, separado das medições cronometradas. O pico é o maior RSS agregado observado e o percentual de CPU usa um núcleo como referência. Processos que encerram entre amostras podem escapar da coleta.

Os scripts exportam a referência de Git para um diretório isolado e usam o mesmo interpretador e binários externos para cada versão. Os vídeos são gerados localmente com desenhos e áudio sintéticos. A comparação de tempo alterna a ordem das execuções e usa um aquecimento seguido de cinco medições por versão. Cada amostra, configuração, métrica de saída e hash fica no JSON em `build/`.

## Caracterização

As oito seções da caracterização coincidiram entre V2 e candidata. Elas registram assinaturas e ajuda/erros de CLI, geometria, janelas e limites, retenção de caixas, identidade, pixels antes do encoding, progresso e cancelamento, argumentos e falhas do FFmpeg, câmera simulada, GUI e auditoria. A fixture faz o YuNet detectar duas faces desenhadas, com uma delas ausente por alguns frames. A GUI foi aberta via Tkinter. O teste carregou a mídia, avançou a timeline, selecionou candidatos e verificou os argumentos enviados à thread e o estado de cancelamento.

Os dois modos de auditoria produziram achados nessa fixture. A comparação verifica os registros, HTML, CSV e imagens. O CSV contém caminhos absolutos por contrato, então a comparação substitui somente o prefixo do diretório isolado de cada execução.

O wheel foi instalado em um ambiente limpo. Os quatro comandos de terminal responderam a `--help`, os cinco entry points estavam presentes e os dois modelos carregaram do wheel. A instalação editável apontou para os mesmos modelos no checkout, e `pip check` passou.

## Desempenho observado

Windows 11, Ryzen 3 PRO 5350GE (8 CPUs lógicas), Python 3.12.8, OpenCV 5.0.0, NumPy 2.5.2, tqdm 4.70.0 e FFmpeg 9.0.1. O encoder medido foi `libx264`, com uma thread OpenCV por processo. Os clipes usam 12 FPS.

Tempo em segundos, mediana e intervalo mínimo–máximo de cinco medições por versão. A variação compara as medianas.

| Cenário | V2 | Candidata | Variação |
| --- | ---: | ---: | ---: |
| Sequencial 720p, 1 s, zero rostos | 0,873 (0,788–1,056) | 0,841 (0,797–1,037) | -3,6% |
| Sequencial 720p, 8 s, um rosto | 2,692 (2,414–2,930) | 3,115 (2,435–3,511) | +15,7% |
| Sequencial 1080p, 1 s, dois rostos | 1,455 (1,348–1,514) | 1,352 (1,271–1,719) | -7,1% |
| Sequencial 1080p, 8 s, dois rostos | 4,740 (4,700–4,830) | 4,864 (4,766–4,940) | +2,6% |
| Seletivo, janelas e alvo manual | 1,879 (1,830–1,989) | 1,856 (1,778–1,913) | -1,2% |
| Chunks, um worker | 4,573 (4,140–5,001) | 4,389 (4,345–4,622) | -4,0% |
| Chunks, dois workers | 4,392 (4,228–5,214) | 4,516 (4,376–4,539) | +2,8% |
| Auditoria integral | 1,489 (1,350–2,306) | 1,266 (1,221–1,542) | -15,0% |
| Auditoria por amostragem | 0,301 (0,294–0,421) | 0,307 (0,292–0,309) | +2,0% |
| Câmera simulada | 0,356 (0,343–0,405) | 0,374 (0,344–0,436) | +5,2% |
| GUI, inicialização | 0,256 (0,242–0,328) | 0,315 (0,238–0,349) | +23,1% |
| GUI, análise | 0,766 (0,666–0,874) | 0,689 (0,643–0,814) | -10,1% |

Os três cenários com diferença de tempo mais relevante foram repetidos com oito medições por versão.

| Cenário | Variação inicial | Variação na repetição | Pares da repetição em que a candidata foi mais lenta |
| --- | ---: | ---: | ---: |
| Sequencial 720p, 8 s | +15,7% | +1,3% | 5/8 |
| Sequencial 1080p, 8 s | +2,6% | +1,5% | 4/8 |
| GUI, inicialização | +23,1% | +9,1% | 5/8 |

Os intervalos de tempo de V2 e candidata se sobrepuseram nos 12 cenários, inclusive nas três repetições. As medianas mais altas diminuíram na repetição. O resultado de desempenho permanece inconclusivo para o critério de zero regressão, em especial na inicialização da GUI. Os dados da repetição estão em `build/v2-comparison-recheck/comparison.json`.

Os sete cenários que geraram MP4 tiveram os mesmos hashes de contêiner e de vídeo e áudio decodificados, com metadados equivalentes. Os dois cenários de auditoria geraram os mesmos relatórios e imagens, com a normalização de diretório mencionada acima.

Os arquivos locais `build/v2-bench-baseline/baseline.json` e `build/v2-comparison/comparison.json` registram as amostras, throughput, métricas de CPU, RSS da árvore de processos, dimensões, duração, tamanho e hashes de saída. CPU e RSS de processos filhos são amostras de aquecimento e não sustentam uma conclusão estatística.

Os clipes de 8 s exercitam o caminho mais longo deste ensaio. Desempenho em vídeos de produção mais extensos, encoders de hardware e latência de uma câmera física ficam fora desta medição. A câmera foi avaliada com entrada e atalhos simulados.

## Origem e licença dos modelos

Os hashes locais correspondem aos identificadores SHA-256 publicados pelo OpenCV Zoo. Os arquivos de licença do upstream acompanham os modelos no wheel.

| Modelo | SHA-256 | Termos |
| --- | --- | --- |
| YuNet 2026may | `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0` | [MIT](../licenses/YuNet-MIT.txt) · [ponteiro LFS](https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx) |
| SFace 2021dec | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | [Apache 2.0](../licenses/SFace-Apache-2.0.txt) · [ponteiro LFS](https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) |

Uma licença para o código do projeto depende de decisão dos seus titulares. Os arquivos acima se referem aos modelos de terceiros.

## Pontos preexistentes para outra mudança

- Em `process_video()`, a inicialização do detector, do encoder e o callback do PID acontecem antes do bloco que fecha a captura e o stdin. Uma falha nessa etapa pode pular a liberação explícita.
- `run_ffmpeg()` espera o processo terminar antes de consumir o pipe de stderr. Um subprocesso que encha o pipe pode deixar a espera pendente. O teste caracteriza a propagação de erros e o cancelamento com um subprocesso simulado.
