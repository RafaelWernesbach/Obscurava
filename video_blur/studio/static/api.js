export async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Operação indisponível.');
  return data;
}

export function upload(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', 'api/project');
    xhr.responseType = 'json';
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.setRequestHeader('X-Video-Name', encodeURIComponent(file.name));
    xhr.upload.onprogress = event => {
      if (event.lengthComputable) onProgress(100 * event.loaded / event.total);
    };
    xhr.onload = () => {
      if (xhr.status === 200) resolve(xhr.response);
      else reject(new Error(xhr.response?.error || 'Não foi possível abrir o vídeo.'));
    };
    xhr.onerror = () => reject(new Error('Conexão com o Studio interrompida.'));
    xhr.send(file);
  });
}

export function download(url, name) {
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
}

export async function saveAs(url, name) {
  const handle = await window.showSaveFilePicker({
    suggestedName: name.replace(/[<>:"/\\|?*]/g, '_'),
    types: [{ description: 'Vídeo MP4', accept: { 'video/mp4': ['.mp4'] } }],
  });
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error('O vídeo exportado não está disponível.');
  await response.body.pipeTo(await handle.createWritable());
}
