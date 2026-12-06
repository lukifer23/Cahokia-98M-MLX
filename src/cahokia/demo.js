const form = document.querySelector('#compare');
const promptInput = document.querySelector('#prompt');
const example = document.querySelector('#example');
const expected = document.querySelector('#expected');
const documentInput = document.querySelector('#document');
const statusLine = document.querySelector('#status');
const answers = document.querySelector('#answers');
const run = document.querySelector('#run');
const depthNames = ['Fast', 'Standard', 'Deep'];

function showStatus(message, error = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle('error', error);
}

example.addEventListener('change', () => {
  if (example.value === 'record') {
    const places = ['the north annex', 'the central archive', 'the municipal depot', 'the east branch'];
    const records = Array.from({length: 108}, (_, index) => {
      const id = `B-${100 + index}`;
      if (id === 'B-184') return '[B-184] On May 18 the signed dispatch moved the blue archive key to locker 47.';
      return `[${id}] The weekly inspection at ${places[index % places.length]} logged seal ${7200 + index} `
        + `against inventory bin ${12 + index % 23}. No change to its custody was recorded.`;
    });
    promptInput.value = 'Where did the signed dispatch move the blue archive key? '
      + 'Answer with the location and cite the record ID. Use only this log.\n\n' + records.join('\n');
    expected.textContent = 'Expected evidence is locker 47 in record B-184.';
  } else if (example.value === 'exact') {
    promptInput.value = 'What is 1937 plus 682? Give the exact integer.';
    expected.textContent = 'Expected answer is 2619. Compare with exact computation enabled and disabled.';
  } else if (example.value === 'missing') {
    promptInput.value = 'The log says R-10 arrived at noon and R-11 arrived at 14:00. '
      + 'When did R-12 arrive? Say if the log leaves it unknown.';
    expected.textContent = 'Expected answer is unknown. An arrival time would be unsupported.';
  }
  expected.hidden = !example.value;
});

promptInput.addEventListener('input', () => {
  example.value = '';
  expected.hidden = true;
});

documentInput.addEventListener('change', async () => {
  const file = documentInput.files[0];
  if (!file) return;
  documentInput.value = '';
  if (file.size > 120 * 1024) {
    showStatus('Choose a text document smaller than 120 KiB.', true);
    return;
  }
  try {
    const text = await file.text();
    promptInput.value = `${promptInput.value}\n\nDocument\n${text}`.trimStart();
    promptInput.dispatchEvent(new Event('input'));
    showStatus('Document loaded. Add your question to the prompt.');
  } catch (error) {
    showStatus(error.message, true);
  }
});

function append(parent, tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  parent.append(element);
  return element;
}

function render(result) {
  showStatus(`Checkpoint update ${result.update.toLocaleString()} · ${result.format}`);
  for (const row of result.answers) {
    const card = append(answers, 'article', '');
    append(card, 'h2', depthNames[row.depth - 1]);
    if (!result.observed_training_depths.includes(row.depth)) {
      append(card, 'p', 'Training at this depth has not been verified.').className = 'muted';
    }
    append(card, 'pre', row.response || '(empty answer)');
    const metrics = append(card, 'dl', '');
    for (const [name, value] of [
      ['Prompt tokens', row.prompt_tokens], ['Generated tokens', row.generated_tokens],
      ['Prefill', `${row.prefill_seconds.toFixed(2)} s`],
      ['First token', `${row.first_token_seconds.toFixed(2)} s`],
      ['Decode', row.decode_tokens_per_second === null ? '—' : `${row.decode_tokens_per_second.toFixed(1)} tokens/s`],
      ['Total', `${row.latency_seconds.toFixed(2)} s`],
      ['Peak MLX allocation', `${(row.mlx_peak_bytes / 2 ** 20).toFixed(0)} MiB`],
    ]) {
      append(metrics, 'dt', name);
      append(metrics, 'dd', value);
    }
    const tool = append(card, 'details', '');
    append(tool, 'summary', `Tool calls (${row.tool_calls.length})`);
    for (const event of row.tool_calls) append(tool, 'pre', JSON.stringify(event, null, 2));
  }
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const depths = Array.from(form.querySelectorAll('[name=depth]:checked'), (input) => Number(input.value));
  if (!depths.length) {
    showStatus('Choose at least one depth.', true);
    return;
  }
  run.disabled = true;
  answers.replaceChildren();
  showStatus(`Running ${depths.map((depth) => depthNames[depth - 1]).join(', ')} sequentially…`);
  try {
    const response = await fetch('/compare', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: promptInput.value, depths, tool: document.querySelector('#tool').checked,
        max_new_tokens: Number(document.querySelector('#budget').value)}),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    render(result);
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    run.disabled = false;
  }
});
