const gallery = document.querySelector('.gallery');
if (gallery) {
  const tabs = gallery.querySelector('.switch');
  const buttons = [...tabs.querySelectorAll('button')];
  const shots = gallery.querySelectorAll('figure');
  function select(index) {
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    shots.forEach((figure, i) => { figure.hidden = i !== index; });
  }
  buttons.forEach((button, i) => button.addEventListener('click', () => select(i)));
  select(0);
  tabs.hidden = false;
}

const field = document.querySelector('input[type=search]');
if (field) {
  field.parentElement.hidden = false;
  const results = document.querySelector('output');
  const sections = document.querySelectorAll('.content section');
  function filter() {
    const term = field.value.trim().toLowerCase();
    let count = 0;
    for (const section of sections) {
      const rows = [...section.querySelectorAll('tr')];
      const topic = section.querySelector('h2').textContent.toLowerCase().includes(term);
      for (const row of rows) {
        row.hidden = !topic && !row.textContent.toLowerCase().includes(term);
        if (!row.hidden) count++;
      }
      section.hidden = !topic && !rows.some(row => !row.hidden);
      document.querySelector('aside a[href="#' + section.id + '"]').hidden = section.hidden;
    }
    results.textContent = term ? (count ? count + ' matching options' : 'No matches. Clear the filter to see all options.') : '';
  }
  field.addEventListener('input', filter);
  field.addEventListener('keydown', event => {
    if (event.key === 'Escape') { field.value = ''; filter(); }
  });
  field.addEventListener('focus', () => {
    if (window.matchMedia('(min-width: 861px)').matches) {
      document.querySelector('.layout').scrollIntoView();
    }
  });
  filter();
}

if (navigator.clipboard) {
  for (const block of document.querySelectorAll('pre')) {
    const button = document.createElement('button');
    button.textContent = 'Copy';
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(block.querySelector('code').textContent);
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Select text';
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 1800);
    });
    block.append(button);
  }
}
