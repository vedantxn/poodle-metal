(() => {
  const legend = document.querySelector('.legend');
  const chart = document.querySelector('.flows');
  const series = Array.from(chart.querySelectorAll('[data-series]'));
  const note = document.getElementById('pair-note');
  const controls = document.querySelector('.switch');
  const metricNote = document.getElementById('metric-note');
  const initialCaption = metricNote.textContent;

  function bind(group, update) {
    group.addEventListener('click', event => {
      const selected = event.target.closest('button');
      if (!selected) return;
      for (const option of group.querySelectorAll('button')) {
        option.setAttribute('aria-pressed', String(option === selected));
      }
      update(selected);
    });
    group.hidden = false;
  }

  bind(legend, button => {
    const key = button.dataset.group;
    const selected = series.filter(g => key === 'all' || g.dataset.series === key);
    for (const g of series) g.classList.toggle('muted', !selected.includes(g));
    const wins = selected.reduce((sum, g) => sum + Number(g.dataset.wins), 0);
    const total = selected.reduce((sum, g) => sum + g.childElementCount, 0);
    const subject = key === 'all' ? 'prompts' : 'prompts in this workload';
    note.textContent = 'Each line pairs the same prompt across engines. ' +
      'V5 was faster on ' + wins + ' of ' + total + ' ' + subject + '.';
  });

  const timeFormat = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
  bind(controls, button => {
    const rate = button.dataset.mode === 'rate';
    const max = rate ? 160 : 2500;
    const format = value => rate ? value.toFixed(2) : timeFormat.format(value);
    for (const row of document.querySelectorAll('tbody tr')) {
      const [base, v5] = (rate ? row.dataset.tps : row.dataset.ms).split(',').map(Number);
      const bar = row.querySelector('.bar');
      bar.style.setProperty('--base', 100 * base / max + '%');
      bar.style.setProperty('--v5', 100 * v5 / max + '%');
      row.cells[2].textContent = format(base);
      row.cells[3].textContent = format(v5);
      row.cells[4].textContent = rate ? row.dataset.rate : row.dataset.time;
    }
    document.getElementById('units').textContent = rate ? 'Tokens/s' : 'Milliseconds';
    document.getElementById('change').textContent = rate ? 'Speedup' : 'Change';
    document.getElementById('metric-label').textContent = rate ?
      'Decode throughput in tokens per second by workload' : 'Mean request latency in milliseconds by workload';
    metricNote.textContent = rate ? initialCaption :
      'Times are in milliseconds. Lower is faster. Each prompt contributes its median full request time across three repetitions. The final column shows the change relative to stock DFlash.';
  });
})();
