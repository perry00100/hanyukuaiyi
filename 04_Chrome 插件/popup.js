const ipt = document.getElementById('input');
const btn = document.getElementById('compress');
const res = document.getElementById('result');

btn.onclick = async () => {
  const text = ipt.value.trim();
  if (!text) return alert('请输入内容');
  res.textContent = '小塘榕树处理中...';
  try {
    const resp = await fetch('http://127.0.0.1:7612/modern2ancient', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await resp.json();
    res.textContent = `【小塘榕树】\n${data.ancient}`;
  } catch (e) {
    res.textContent = '错误：请先启动本地API服务';
  }
};