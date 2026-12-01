# Blur de rostos em vídeo

Ferramentas em Python para detectar, acompanhar e desfocar rostos em vídeos ou em uma câmera. A interface gráfica permite selecionar pessoas e marcar regiões por trecho. A linha de comando oferece processamento sequencial, processamento em paralelo e auditoria da saída.

## Instalação

Use Python 3.12 ou superior. Para a interface gráfica, a instalação do Python precisa incluir Tkinter. O processamento de arquivos também requer o executável do FFmpeg no `PATH`.

No Windows, execute na raiz do repositório:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
ffmpeg -version
```

O [`pyproject.toml`](pyproject.toml) declara as versões do OpenCV Contrib, NumPy e tqdm. A instalação inclui os modelos ONNX da pasta `video_blur/models/`: o YuNet detecta rostos e o SFace é usado para comparar identidades. Quando o SFace não está disponível, o código usa um descritor visual alternativo.

Se usar uma cópia local do FFmpeg, adicione ao `Path` o diretório `bin` que contém `ffmpeg.exe` e abra um novo terminal. Para ativar o ambiente no PowerShell, use `.\.venv\Scripts\Activate.ps1`. Sem ativação, execute os comandos pelo caminho completo, por exemplo `.\.venv\Scripts\video-blur.exe`.

## Interface gráfica

```powershell
video-blur-gui
```

1. Abra o vídeo e escolha onde salvar a saída.
2. Para selecionar pessoas específicas, deixe **Blur seletivo** ligado, clique em **Analisar video** e marque as pessoas desejadas. Desligue o blur seletivo para aplicar a detecção automática a todos os rostos encontrados.
3. Para adicionar uma caixa manual, use a seleção de região ou marque o intervalo na timeline.
4. Confira os parâmetros e clique em **Processar**.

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
| **Deteccao** | `--detection-max-side` | Reduzir o limite de 640 px acelera a detecção em arquivos, mas pode ocultar rostos pequenos do detector. |
| **Detect every** | `--detect-every` | Aumentar o intervalo padrão de 10 frames reduz chamadas ao detector e pode deixar aparições breves sem blur. |
| **Particionar**, **Chunk s**, **Workers** | `--chunk-seconds`, `--workers` | O modo por partes distribui os trechos entre processos. Cada trecho dura 300 s por padrão, com 2 s de sobreposição. Para usar dois workers, o vídeo precisa gerar ao menos dois trechos. |
| **Threads CV** | `--opencv-threads` | Limita as threads do OpenCV por worker. O valor `0` é automático. |
| **Encoder**, **Preset**, **CRF** | `--encoder`, `--preset`, `--crf` | Controlam a codificação. O padrão é `libx264` com `veryfast` e CRF 18. `h264_amf` e `h264_mf` dependem do FFmpeg e do hardware. |
| **Amostras** | Interface gráfica | Controla quantos frames a busca por pessoas analisa. Menos amostras aceleram essa etapa, mas podem deixar pessoas fora da seleção. |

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
| `video_blur/cli/`, `gui/` | Comandos de terminal e interface Tkinter. |

As rotinas podem ser usadas em outros scripts Python:

```python
from video_blur.video import process_video

process_video("entrada.mp4", "saida.mp4", detect_every=5)
```
