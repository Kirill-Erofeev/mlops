const form = document.querySelector('#chat');
const question = form.elements.question;
const submit = form.querySelector('[type=submit]');
const thread = document.querySelector('#thread');
const matches = document.querySelector('#matches');
const listings = document.querySelector('#listings');
const numeric = new Intl.NumberFormat('ru-RU');

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

for (const example of form.querySelectorAll('.examples button')) {
  example.addEventListener('click', () => {
    question.value = example.textContent;
    question.focus();
  });
}

function showListing(doc, index) {
  const card = element('article', '', 'listing card');
  const label = doc.rooms === 0 ? 'Студия' : doc.rooms + '-комн. квартира';
  card.append(element('h3', '[' + (index + 1) + '] ' + label));
  card.append(element('strong', numeric.format(doc.price) + ' ₽'));
  card.append(element('p', numeric.format(doc.area) + ' м² · Этаж ' + doc.floor + ' из ' + doc.total_floors));
  const details = element('details', '');
  details.append(element('summary', 'Описание из архива'), element('p', doc.description));
  card.append(details);
  listings.append(card);
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || submit.disabled) return;
  const cloud = form.elements.cloud?.checked ?? false;
  const headers = {'Content-Type': 'application/json'};
  if (form.elements.token) headers.Authorization = 'Bearer ' + form.elements.token.value;
  submit.disabled = true;
  question.value = '';
  document.querySelector('.intro').hidden = true;
  matches.hidden = true;
  listings.replaceChildren();
  const pending = element('p', cloud ? 'Ищу объявления и запрашиваю ответ…' : 'Ищу объявления…', 'reply');
  thread.append(element('p', text, 'question'), pending);
  thread.scrollTop = thread.scrollHeight;
  try {
    const response = await fetch('/api/chat', {
      method: 'POST', headers, body: JSON.stringify({question: text, cloud})
    });
    const data = await response.json();
    if (!response.ok) {
      pending.textContent = data.error || 'Запрос не выполнен.';
      if (!question.value) question.value = text;
      return;
    }
    const label = data.mode === 'cloud' ? 'Ответ BlockRun' : 'Локальный поиск';
    pending.replaceChildren(element('strong', label), document.createTextNode(data.answer));
    data.documents.forEach(showListing);
    matches.hidden = !data.documents.length;
  } catch {
    pending.textContent = 'Не удалось получить ответ от сервиса.';
    if (!question.value) question.value = text;
  } finally {
    submit.disabled = false;
    thread.scrollTop = thread.scrollHeight;
  }
});
