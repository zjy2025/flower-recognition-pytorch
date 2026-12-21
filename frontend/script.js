// 前端：上传图片 -> 调用后端 /predict -> 渲染真实模型返回结果
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const preview = document.getElementById('preview');
const previewWrap = document.getElementById('preview-wrap');
const fileInfo = document.getElementById('file-info');
const predictBtn = document.getElementById('predict-btn');
const resetBtn = document.getElementById('reset-btn');
const resultBox = document.getElementById('result');
const loading = document.getElementById('loading');
const errorBox = document.getElementById('error');
const placeholder = document.getElementById('placeholder');
let selectedFile = null;

// 加载模型信息
fetch('/model-info').then(r => r.json()).then(d => {
  document.getElementById('model-status').textContent =
    `模型状态：已加载 · ${d.model_name} · 输入 ${d.input_size}×${d.input_size}`;
}).catch(() => {
  document.getElementById('model-status').textContent = '模型状态：加载失败';
});

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.style.background = '#f0f8f2'; });
dropzone.addEventListener('dragleave', () => { dropzone.style.background = ''; });
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.style.background = '';
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => { if (e.target.files[0]) setFile(e.target.files[0]); });

function setFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!['jpg', 'jpeg', 'png', 'webp'].includes(ext)) { showError('不支持的图片格式'); return; }
  if (file.size > 10 * 1024 * 1024) { showError('文件超过 10MB'); return; }
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  previewWrap.hidden = false;
  fileInfo.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  predictBtn.disabled = false;
  resultBox.hidden = true; placeholder.hidden = true; errorBox.hidden = true;
}

predictBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  loading.hidden = false; predictBtn.disabled = true; errorBox.hidden = true;
  const form = new FormData(); form.append('file', selectedFile);
  try {
    const resp = await fetch('/predict', { method: 'POST', body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '推理失败');
    document.getElementById('pred-class').textContent = data.prediction + ' (' + data.category_cn + ')';
    document.getElementById('confidence').textContent = (data.confidence * 100).toFixed(2) + '%';
    document.getElementById('latency').textContent = data.latency_ms + ' ms';
    document.getElementById('model-name').textContent = data.model_name;
    const top3 = document.getElementById('top3'); top3.innerHTML = '';
    data.top3.forEach(item => {
      const div = document.createElement('div'); div.className = 'top3-item';
      div.innerHTML = `<span class="name">${item.class}</span>
        <span class="bar"><div style="width:${(item.score*100).toFixed(1)}%"></div></span>
        <span class="score">${(item.score*100).toFixed(1)}%</span>`;
      top3.appendChild(div);
    });
    resultBox.hidden = false;
  } catch (e) {
    showError(e.message);
  } finally {
    loading.hidden = true; predictBtn.disabled = false;
  }
});

resetBtn.addEventListener('click', () => {
  selectedFile = null; fileInput.value = '';
  previewWrap.hidden = true; resultBox.hidden = true;
  placeholder.hidden = false; errorBox.hidden = true; predictBtn.disabled = true;
});

function showError(msg) {
  errorBox.textContent = '错误：' + msg; errorBox.hidden = false;
  resultBox.hidden = true; loading.hidden = true;
}
