# Blur de rostos em vídeo

Ferramentas em Python para detectar, acompanhar e borrar rostos em vídeos ou em uma câmera. O projeto inclui uma interface gráfica, processamento em partes e uma auditoria que ajuda a identificar possíveis falhas no resultado.

## Requisitos

- Python com Tkinter (o ambiente existente usa Python 3.12).
- `opencv-contrib-python`, `numpy` e `tqdm`.
- FFmpeg disponível no `PATH` para processar vídeos com `blur.py` ou `blur_chunked.py` e pela interface.
- O arquivo `face_detection_yunet_2026may.onnx` na raiz do projeto. O arquivo `face_recognition_sface_2021dec.onnx` é usado para reconhecimento facial quando disponível; sem ele, o programa utiliza um descritor visual alternativo.

No Windows, a partir da pasta do projeto, crie um ambiente e instale as dependências:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install opencv-contrib-python numpy tqdm
```

O ambiente usado no desenvolvimento contém `opencv-contrib-python==5.0.0.93`, `numpy==2.5.2` e `tqdm==4.70.0`. Se já houver uma pasta `venv` válida, não é necessário criá-la novamente.

Confira o FFmpeg com `ffmpeg -version`. Se estiver usando a cópia dentro deste projeto, adicione ao `Path` a pasta que contém `ffmpeg.exe`, por exemplo `C:\dev\python\ffmpeg-9.0.1-essentials_build\bin`. Abra um novo terminal depois de alterar o `Path`.

## Interface gráfica

```powershell
.\venv\Scripts\python.exe blur_gui.py
```

1. Escolha o vídeo de entrada e o arquivo de saída.
2. Use **Analisar video** para encontrar e agrupar rostos; escolha as pessoas quando usar **Blur seletivo**.
3. Se necessário, use a timeline para adicionar uma caixa manual a um trecho.
4. Ajuste os parâmetros e clique em **Processar**.

Os controles incluem resolução e intervalo da detecção, rastreamento, confiança, retenção das caixas, seleção por similaridade, encoder e processamento em partes. Para ver o significado e os padrões de cada opção, consulte também `--help` nos comandos abaixo.

## Linha de comando

Processamento básico:

```powershell
.\venv\Scripts\python.exe blur.py entrada.mp4 saida.mp4
```

Para selecionar manualmente uma região em um frame:

```powershell
.\venv\Scripts\python.exe blur.py entrada.mp4 saida.mp4 --select-person
```

Para processar em partes, com dois workers e trechos de 90 segundos:

```powershell
.\venv\Scripts\python.exe blur_chunked.py entrada.mp4 saida.mp4 `
  --workers 2 --chunk-seconds 90 --overlap-seconds 2
```

O padrão dos trechos é 300 segundos, com sobreposição de 2 segundos. Um vídeo que caiba em um único trecho não aproveita múltiplos workers. Mais workers e trechos menores podem acelerar o processamento, mas também aumentam a disputa por recursos e a sobrecarga.

Para acessar a câmera:

```powershell
.\venv\Scripts\python.exe blur_realtime.py --camera 0
```

Na janela da câmera, pressione `s` para selecionar uma região manual, `c` para limpá-la e `q` para sair. Use `--output saida.mp4` para gravar o resultado sem áudio.

Cada script aceita `--help` para listar suas opções, por exemplo:

```powershell
.\venv\Scripts\python.exe blur_chunked.py --help
```

## Auditoria

Compare o vídeo original com o processado:

```powershell
.\venv\Scripts\python.exe audit_blur.py entrada.mp4 saida.mp4
```

O comando gera um relatório HTML, um CSV e imagens de regiões suspeitas. Para uma varredura mais rápida, é possível amostrar frames e reduzir a resolução da detecção:

```powershell
.\venv\Scripts\python.exe audit_blur.py entrada.mp4 saida.mp4 --every 10 --detect-max-side 480
```

Para procurar rostos detectáveis apenas no vídeo processado:

```powershell
.\venv\Scripts\python.exe audit_blur.py saida.mp4 --processed-only
```

Analisar menos frames ou usar resolução menor pode deixar falhas passarem. A auditoria usa detecção facial e métricas heurísticas: revise o vídeo e os resultados antes de compartilhá-los. Ela não garante que todas as pessoas estejam irreconhecíveis.

## Como funciona e ajustes de desempenho

O YuNet detecta rostos em frames reduzidos; rastreadores do OpenCV acompanham as regiões entre detecções. O SFace permite comparar rostos para o blur seletivo. O desfoque é aplicado às regiões ampliadas no frame original. O modo por partes processa trechos em paralelo e usa o FFmpeg para gerar o vídeo final.

- **Detecção:** o padrão é lado máximo de 640 pixels e detecção a cada 10 frames. Reduzir a resolução ou aumentar o intervalo pode acelerar, com risco de perder rostos pequenos ou aparições breves.
- **Encoder:** `libx264` é o padrão; `h264_amf` e `h264_mf` dependem do suporte do FFmpeg e do hardware. A aceleração do encoder não implica que a detecção rode na GPU.
- **Qualidade:** em `libx264`, presets mais rápidos costumam gerar arquivos maiores para uma qualidade semelhante; CRF menor normalmente aumenta qualidade e tamanho. Os encoders de hardware usam parâmetros de qualidade próprios.
- **Amostras:** reduzir a quantidade usada na análise da interface acelera a seleção inicial, mas pode deixar pessoas de fora.

## Arquivos principais

- `blur.py`: processamento principal de vídeo.
- `blur_gui.py`: interface gráfica.
- `blur_chunked.py`: processamento em partes.
- `blur_realtime.py`: processamento da câmera.
- `audit_blur.py`: relatório de possíveis falhas de blur.
