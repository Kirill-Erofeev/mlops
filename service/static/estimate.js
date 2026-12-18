const form = document.querySelector('#estimate');
const money = new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 0});
const errorBox = form.querySelector('.error');
const amount = document.querySelector('#amount');
const unit = document.querySelector('#unit');
let revision = 0;
form.addEventListener('input', () => {
  revision++;
  errorBox.hidden = true;
  amount.textContent = '— ₽';
  unit.textContent = 'Обновите расчёт';
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  const version = revision;
  const data = Object.fromEntries(new FormData(form));
  const headers = {'Content-Type': 'application/json'};
  if (data.token) headers.Authorization = 'Bearer ' + data.token;
  delete data.token;
  const button = form.querySelector('button');
  button.disabled = true;
  errorBox.hidden = true;
  try {
    const response = await fetch('/api/numbers', {
      method: 'POST', headers, body: JSON.stringify(data)
    });
    const body = await response.json();
    if (version !== revision) return;
    if (!response.ok) {
      errorBox.textContent = body.data;
      errorBox.hidden = false;
      return;
    }
    amount.textContent = money.format(body.data) + ' ₽';
    unit.textContent = money.format(body.data / Number(data.area)) + ' ₽ за м²';
  } catch {
    errorBox.textContent = 'Нет ответа от сервиса. Попробуйте ещё раз.';
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
  }
});
