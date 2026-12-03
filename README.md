# Obscurava

Ferramentas em Python para detectar, acompanhar e desfocar rostos em vídeos ou em uma câmera. A interface gráfica permite selecionar pessoas e marcar regiões por trecho. A linha de comando oferece processamento sequencial, processamento em paralelo e auditoria da saída.

## Instalação

Use Python 3.12 ou superior. O Studio usa um navegador, e o processamento de arquivos requer o FFmpeg no `PATH`.

No Windows, execute na raiz do repositório:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
ffmpeg -version
```

O [`pyproject.toml`](pyproject.toml) declara as versões do OpenCV Contrib, NumPy e tqdm. A instalação inclui os modelos ONNX da pasta `video_blur/models/`: o YuNet detecta rostos e o SFace é usado para comparar identidades. Quando o SFace não está disponível, o código usa um descritor visual alternativo.

Se usar uma cópia local do FFmpeg, adicione ao `Path` o diretório `bin` que contém `ffmpeg.exe` e abra um novo terminal. Para ativar o ambiente no PowerShell, use `.\.venv\Scripts\Activate.ps1`. Sem ativação, execute os comandos pelo caminho completo, por exemplo `.\.venv\Scripts\video-blur.exe`.

## Obscurava — Visual Privacy Studio

```powershell
video-blur-gui
```

O comando abre a interface no navegador. O Python roda em `127.0.0.1` e usa uma URL temporária da sessão. Também é possível iniciar com `python blur_gui.py` ou usar `video-blur-gui --no-browser` para obter o endereço no terminal.

1. Use **Abrir vídeo**. A timeline permite arrastar o cursor, ir para um tempo e avançar ou voltar um quadro. Se o navegador não reproduzir o formato original, **Preparar reprodução** cria uma prévia local pelo FFmpeg.
2. Use **Analisar vídeo** e selecione as pessoas desejadas para o **Blur seletivo**. As faixas na timeline são estimativas a partir da amostragem. Desligue a seleção por identidade para aplicar a detecção automática a todos os rostos encontrados.
3. Use **Região manual** para desenhar na prévia. Defina um intervalo ou deixe o rastreador seguir até o fim. No painel de configurações, **Frame manual** permite começar em um quadro específico.
4. Confira as configurações e clique em **Exportar vídeo** para processar e baixar o MP4. Use **Ver resultado** para revisar o vídeo com o desfoque aplicado. Em **Visão geral**, você pode baixar o vídeo novamente ou escolher o destino com **Salvar como…** quando o navegador oferecer esse recurso. O rodapé mostra progresso e permite interromper as operações.
5. Em **Auditoria**, compare o original com o exportado ou procure rostos detectáveis apenas no resultado. Abra o HTML no navegador ou baixe o CSV e o ZIP com o relatório e suas imagens.

Ao importar um vídeo, o Obscurava cria uma cópia temporária na própria máquina. Salve os resultados que quiser manter antes de usar **Encerrar Obscurava** ou `Ctrl+C` no terminal.

### Tempo real

Abra **Tempo real**, escolha o índice da câmera (normalmente `0`) e clique em **Iniciar câmera**. O OpenCV captura, detecta e desfoca os rostos. O navegador exibe a prévia já processada.

Use **Região manual** ou `s` para selecionar uma caixa no vídeo, **Limpar região** ou `c` para removê-la e `q` para parar a câmera. Ative **Gravar saída sem áudio** antes de iniciar para baixar um MP4 ao terminar.

O Studio informa a abertura, a captura e o encerramento. Uma falha de inicialização é identificada separadamente de uma falha de leitura durante a captura. Uma leitura malsucedida encerra a captura com erro; não há reconexão automática. Se uma leitura em andamento falhar ao mesmo tempo que uma parada é solicitada, a falha é informada. A parada é cooperativa: operações nativas bloqueadas podem atrasar o encerramento, uma nova sessão e o fechamento do Studio. A câmera e o gravador são liberados pela própria thread de captura, sem forçar uma liberação concorrente.

Ao terminar uma gravação, o Studio fecha o gravador e tenta decodificar todos os quadros do MP4, comparando a quantidade com a enviada ao gravador. Arquivos sem quadros, que não abrem ou que não passam nessa verificação não são oferecidos para download. Essa validação pode demorar em gravações longas; ela não verifica a qualidade visual nem garante que todos os rostos tenham sido detectados ou desfocados. Uma gravação validada após uma falha de captura aparece como **parcial**; após uma parada normal, como **concluída**. Uma falha ao finalizar o gravador é informada separadamente e o arquivo não é disponibilizado.

Cada sessão usa um arquivo próprio. Gravações válidas anteriores continuam disponíveis na lista mesmo após iniciar outra sessão ou ocorrer uma falha de início. Os arquivos permanecem no diretório temporário do Studio até seu fechamento normal: salve os MP4s antes de fechar. Não há persistência entre execuções nem limpeza automática por limite de espaço; gravações e arquivos inválidos ou incompletos podem ocupar espaço temporário até o encerramento. Uma interrupção abrupta do processo pode impedir tanto a finalização do MP4 quanto a limpeza do diretório temporário. A taxa de reprodução continua sendo a configurada para a gravação e pode diferir do tempo real quando o processamento não acompanha essa taxa.

## Linha de comando

```powershell
video-blur entrada.mp4 saida.mp4
video-blur entrada.mp4 saida.mp4 --select-person
video-blur-chunks entrada.mp4 saida.mp4 --workers 2 --chunk-seconds 90 --overlap-seconds 2
video-blur-camera --camera 0
```

Na janela da câmera, use `s` para selecionar uma região, `c` para limpar a seleção e `q` para sair. Use `--output saida.mp4` para gravar sem áudio. Os quatro comandos de terminal aceitam `--help`.

Os atalhos antigos continuam disponíveis na raiz do repositório. Com o ambiente ativado, execute `python blur.py`, `python blur_chunked.py`, `python blur_gui.py`, `python blur_realtime.py` ou `python audit_blur.py`, com os argumentos de cada ferramenta.

## Desempenho

| Interface | Parâmetro | Efeito |
| --- | --- | --- |
| **Lado máximo** | `--detection-max-side` | Reduzir o limite de 640 px acelera a detecção em arquivos, mas pode ocultar rostos pequenos do detector. |
| **Detectar a cada N frames** | `--detect-every` | Aumentar o intervalo padrão de 10 frames reduz chamadas ao detector e pode deixar aparições breves sem blur. |
| **Processar em partes**, **Duração do trecho**, **Workers** | `--chunk-seconds`, `--workers` | O modo por partes distribui os trechos entre processos. Cada trecho dura 300 s por padrão, com 2 s de sobreposição. Para usar dois workers, o vídeo precisa gerar ao menos dois trechos. |
| **Threads OpenCV** | `--opencv-threads` | Limita as threads do OpenCV por worker. O valor `0` é automático. |
| **Encoder**, **Preset**, **CRF / qualidade** | `--encoder`, `--preset`, `--crf` | Controlam a codificação. O padrão é `libx264` com `veryfast` e CRF 18. `h264_amf` e `h264_mf` dependem do FFmpeg e do hardware. |
| **Amostras de análise** | Studio | Controla quantos frames a busca por pessoas analisa. Menos amostras aceleram essa etapa, mas podem deixar pessoas fora da seleção. |

A detecção e o rastreamento usam frames reduzidos. O desfoque é aplicado na resolução original e a aceleração por hardware dos encoders atua na codificação.

## Auditoria

```powershell
video-blur-audit entrada.mp4 saida.mp4
video-blur-audit saida.mp4 --processed-only
video-blur-audit entrada.mp4 saida.mp4 --every 10 --detect-max-side 480
```

O primeiro comando compara o original e o processado. O segundo procura rostos detectáveis só no vídeo de saída. O terceiro analisa um a cada dez frames em resolução menor para acelerar a busca. A pasta `audit_report/` recebe HTML, CSV e imagens de regiões suspeitas. Use `--output-dir` para escolher outro destino.

A auditoria sinaliza suspeitas com base em detecção, nitidez, diferença entre recortes e sobreposição. Use o relatório para orientar a revisão visual, pois a amostragem e as limitações do detector podem deixar exposições passarem. O relatório comparativo inclui recortes do original.

## Estrutura

| Módulo | Responsabilidade |
| --- | --- |
| `video_blur/detection.py`, `identity.py`, `tracking.py` | Detecção YuNet, comparação de rostos e rastreamento. |
| `video_blur/geometry.py`, `effects.py`, `timeline.py` | Operações com caixas, desfoque e intervalos de frames. |
| `video_blur/media.py`, `encoding.py` | Leitura de vídeo e integração com FFmpeg. |
| `video_blur/video.py`, `chunks.py`, `camera.py` | Processamento sequencial, execução em paralelo e câmera. |
| `video_blur/selection.py` | Amostragem e agrupamento de rostos para seleção. |
| `video_blur/audit/` | Métricas, varredura e exportação dos relatórios. |
| `video_blur/studio/` | Interface HTML, servidor local, tarefas em segundo plano e adaptador de câmera. |
| `video_blur/cli/`, `gui/` | Comandos de terminal e código da interface Tkinter anterior. |

As rotinas podem ser usadas em outros scripts Python:

```python
from video_blur.video import process_video

process_video("entrada.mp4", "saida.mp4", detect_every=5)
```

O [guia de manutenção da V2](docs/MANUTENCAO.md) registra os benchmarks anteriores ao Studio e a origem dos modelos. Para testar o Studio no Chromium com vídeo e câmera sintéticos, instale `playwright` no ambiente de desenvolvimento e execute `python tools/studio_smoke.py --browser "caminho/do/chromium.exe"`.
