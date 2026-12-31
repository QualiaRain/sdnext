import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { transformSync } from 'esbuild';

const source = readFileSync(new URL('../ui/progressBar.ts', import.meta.url), 'utf8');
const { code } = transformSync(source, { loader: 'ts', format: 'cjs' });

function setup() {
  const requests = [];
  const timers = [];
  const storage = new Map();
  const button = { style: {} };
  const elements = { control_generate: button };
  let notifications = 0;
  let completions = 0;
  const root = { querySelectorAll: () => [] };
  const context = {
    module: { exports: {} },
    window: { opts: {}, waitForUiReady: false },
    document: {
      hidden: false,
      getElementById: (id) => elements[id] || null,
    },
    localStorage: {
      setItem: (key, value) => storage.set(key, value),
      getItem: (key) => storage.get(key),
      removeItem: (key) => storage.delete(key),
    },
    setTimeout: (callback) => timers.push(callback),
    require: (name) => {
      if (name === './logger') return {
        log() {},
        debug() {},
        error() {},
        escapeMarkup: (text) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;'),
        xhrPost: (url, data, success, error) => requests.push({ url, data, success, error }),
      };
      if (name === './script') return { gradioApp: () => root };
      if (name === './notification') return { sendNotification: () => { notifications += 1; } };
      throw new Error(`Unexpected import: ${name}`);
    },
  };
  vm.runInNewContext(code, context);
  const start = (id) => context.module.exports.requestProgress(id, null, null, () => { completions += 1; });
  const reply = (id, preview, state) => {
    const request = requests.find((item) => item.data.id_task === id && (item.data.id_live_preview !== -1) === preview);
    assert.ok(request);
    request.success({ progress: 0, eta: 0, ...state });
  };
  return { start, reply, button, elements, storage, requests, timers, counts: () => ({ notifications, completions }) };
}

test('queued monitors cannot overwrite the running task', () => {
  const monitor = setup();
  monitor.start('running');
  monitor.reply('running', false, { active: true, job: 'Sampling', progress: 0.5, eta: 10 });
  const runningLabel = monitor.button.innerText;
  monitor.start('queued');
  monitor.reply('queued', false, { queued: true, textinfo: 'Queued...' });
  assert.equal(monitor.button.innerText, runningLabel);
  monitor.reply('running', true, { active: true, job: 'Sampling', progress: 0.6, eta: 8 });
  assert.match(monitor.button.innerText, /60%/);
  monitor.reply('queued', true, { queued: true, textinfo: 'Queued...' });
  assert.match(monitor.button.innerText, /60%/);
});

test('finishing an older task preserves newer progress and recovery id', () => {
  const monitor = setup();
  monitor.start('old');
  monitor.start('new');
  monitor.reply('new', false, { active: true, job: 'Story' });
  monitor.reply('old', false, { completed: true });
  assert.equal(monitor.button.innerText, 'Story ...');
  assert.equal(monitor.storage.get('task'), 'new');
});

test('both polling channels finish once and ignore stale responses and timers', () => {
  const monitor = setup();
  monitor.start('task');
  monitor.reply('task', false, { active: true, job: 'Story' });
  monitor.reply('task', true, { completed: true });
  monitor.reply('task', false, { completed: true });
  monitor.reply('task', true, { active: true, job: 'Story' });
  const count = monitor.requests.length;
  for (const timer of monitor.timers) timer();
  assert.equal(monitor.requests.length, count);
  assert.equal(monitor.button.innerText, 'Generate');
  assert.equal(monitor.storage.has('task'), false);
  assert.deepEqual(monitor.counts(), { notifications: 1, completions: 1 });
});

test('remaining queued work is displayed after the active task completes', () => {
  const monitor = setup();
  monitor.start('active');
  monitor.start('queued');
  monitor.reply('active', false, { active: true, job: 'Story' });
  monitor.reply('queued', false, { queued: true, textinfo: 'Queued...' });
  monitor.reply('active', true, { completed: true });
  assert.match(monitor.button.innerText, /Queued/);
});

test('a stopped task is polled until it ends', () => {
  const monitor = setup();
  monitor.start('task');
  monitor.reply('task', false, { active: true, job: 'Story' });
  const timers = monitor.timers.length;
  monitor.reply('task', false, { active: true, interrupted: true, job: 'Story' });
  assert.equal(monitor.button.innerText, 'Generate');
  assert.equal(monitor.timers.length, timers + 1);
  assert.deepEqual(monitor.counts(), { notifications: 0, completions: 0 });
  monitor.timers.at(-1)();
  monitor.requests.at(-1).success({ completed: true });
  assert.equal(monitor.storage.has('task'), false);
  assert.deepEqual(monitor.counts(), { notifications: 1, completions: 1 });
});

test('the last poll of a finished task keeps the performance summary', () => {
  const monitor = setup();
  monitor.elements['control-performance'] = { dataset: {} };
  monitor.start('first');
  monitor.reply('first', false, { active: true, job: 'Story' });
  assert.match(monitor.elements['control-performance'].innerHTML, /State Active \| Job Story/);
  monitor.elements['control-performance'] = { dataset: {}, innerHTML: 'summary' }; // the result of the run replaces the element
  monitor.reply('first', false, { completed: true, job: 'Starting', textinfo: 'Starting' });
  assert.equal(monitor.elements['control-performance'].innerHTML, 'summary');
  monitor.start('second');
  monitor.reply('second', false, { active: true, job: 'Story' });
  monitor.reply('second', false, { completed: true, job: 'Starting', textinfo: 'Starting' }); // a run in another tab brings no summary
  assert.equal(monitor.elements['control-performance'].innerHTML, '<p>⏱ State Completed');
});

test('a task beside the current one does not hide its progress', () => {
  const monitor = setup();
  monitor.start('caption');
  monitor.reply('caption', false, { active: true, job: 'Caption', steps: null, progress: null });
  assert.match(monitor.button.innerText, /Caption/);
  monitor.start('running');
  monitor.reply('running', false, { active: true, job: 'Text', steps: 20, progress: 0.5, eta: 10 });
  monitor.reply('caption', false, { active: true, job: 'Caption', steps: null, progress: null });
  assert.match(monitor.button.innerText, /Text 50%/);
});

test('the info text of a task is shown as text', () => {
  const monitor = setup();
  monitor.elements['control-performance'] = { dataset: {} };
  monitor.start('task');
  monitor.reply('task', false, { active: true, job: 'Process', textinfo: '<img src=x>.png' });
  assert.match(monitor.elements['control-performance'].innerHTML, /Job Process: &lt;img src=x>\.png/);
  assert.equal(monitor.button.title.includes('<img src=x>.png'), true);
});

// ui/ui.ts: the names the Delete button of a gallery reads from the page

const uiCode = transformSync(readFileSync(new URL('../ui/ui.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'cjs' }).code;

function setupGalleries(galleries, selected = {}, rect = { width: 8, height: 8, top: 0, left: 0, bottom: 8, right: 8 }) {
  const thumb = (id) => (src, i) => ({ // src is the link as the browser resolves it
    parentElement: {},
    classList: { contains: (name) => name === 'selected' && selected[id] === i },
    click: () => { selected[id] = i; },
    querySelector: () => ({ src: new URL(src).href, getAttribute: () => src, getBoundingClientRect: () => rect }),
  });
  const root = {
    getElementById: () => null,
    querySelectorAll: (selector) => {
      if (!selector.includes('.thumbnail-small') || selector.includes('.selected') || selector.includes('.tabitem')) return [];
      const own = Object.keys(galleries).filter((id) => !/^(#|\[id=")/.test(selector) || selector.startsWith(`#${id} `) || selector.startsWith(`[id="${id}"] `));
      return own.flatMap((id) => galleries[id].map(thumb(id)));
    },
  };
  const noop = new Proxy({}, { get: () => () => undefined });
  const context = {
    module: { exports: {} },
    window: { innerHeight: 100, innerWidth: 100 },
    document: { documentElement: {} },
    require: (name) => (name === './script' ? { gradioApp: () => root, onAfterUiUpdate() {} } : noop),
  };
  vm.runInNewContext(uiCode, context);
  return (tabname) => JSON.parse(JSON.stringify(context.window.selected_gallery_files(tabname)));
}

test('the delete button reads the names as the links hold them', () => {
  const read = setupGalleries({ txt2img_gallery: ['http://127.0.0.1:7860/file=/out/100% art/a%20b.png', 'http://127.0.0.1:7860/file=/out/100% art/c d.png'] });
  assert.deepEqual(read('txt2img'), [['/out/100% art/a%20b.png', '/out/100% art/c d.png'], -1]);
});

test('the delete button keeps names that hold the text of the link', () => {
  const read = setupGalleries({ txt2img_gallery: ['http://127.0.0.1:7860/file=/out/a file=b.png', 'http://127.0.0.1:7860/file=/out/file=c/d.png'] });
  assert.deepEqual(read('txt2img'), [['/out/a file=b.png', '/out/file=c/d.png'], -1]);
});

test('the delete button counts images outside the window', () => {
  const below = { width: 8, height: 8, top: 200, left: 0, bottom: 208, right: 8 };
  const read = setupGalleries({ txt2img_gallery: ['http://127.0.0.1:7860/file=/out/a.png', 'http://127.0.0.1:7860/file=/out/b.png'] }, { txt2img_gallery: 1 }, below);
  assert.deepEqual(read('txt2img'), [['/out/a.png', '/out/b.png'], 1]);
});

test('the delete button finds the selected image of a hidden gallery', () => {
  const hidden = { width: 0, height: 0, top: 0, left: 0, bottom: 0, right: 0 };
  const read = setupGalleries({ txt2img_gallery: ['http://127.0.0.1:7860/file=/out/a.png', 'http://127.0.0.1:7860/file=/out/b.png'] }, { txt2img_gallery: 1 }, hidden);
  assert.deepEqual(read('txt2img'), [['/out/a.png', '/out/b.png'], 1]); // -1 deletes all of them
});

test('the delete of the last image selects the one before it', () => {
  const links = ['a', 'b', 'c'].map((name) => `http://127.0.0.1:7860/file=/out/${name}.png`);
  const galleries = { txt2img_gallery: [...links] };
  const selected = { txt2img_gallery: 2 };
  const read = setupGalleries(galleries, selected);
  for (const index of [2, 1, 0]) {
    assert.equal(read('txt2img')[1], index); // -1 deletes all of them
    galleries.txt2img_gallery.pop();
    if (selected.txt2img_gallery >= galleries.txt2img_gallery.length) delete selected.txt2img_gallery; // as the gallery does with the new list
  }
  const middle = { txt2img_gallery: 1 };
  assert.equal(setupGalleries({ txt2img_gallery: links }, middle)('txt2img')[1], 1);
  assert.equal(middle.txt2img_gallery, 1); // the next image takes its place
  const closed = {};
  assert.equal(setupGalleries({ txt2img_gallery: links }, closed)('txt2img')[1], -1);
  assert.deepEqual(closed, {});
});

test('the delete button of a tab leaves out the other galleries', () => {
  const read = setupGalleries({ adapter: ['http://127.0.0.1:7860/file=/in/x.png'], txt2img_gallery: ['http://127.0.0.1:7860/file=/out/a.png', 'http://127.0.0.1:7860/file=/out/b.png'], control_gallery: ['http://127.0.0.1:7860/file=/out/c.png'] }, { adapter: 0, txt2img_gallery: 0 });
  assert.deepEqual(read('txt2img'), [['/out/a.png', '/out/b.png'], 0]);
});

test('the gallery tab reads the images of its own gallery only', () => {
  const read = setupGalleries({ txt2img_gallery: ['http://127.0.0.1:7860/file=/out/result.png'], gallery_gallery: ['http://127.0.0.1:7860/file=/out/opened.png'] });
  assert.deepEqual(read('gallery'), [['/out/opened.png'], -1]); // with the results of other tabs the server shows those in the gallery tab, and its next delete removes their files
});

// ui/script.ts: the hotkeys

const scriptCode = transformSync(readFileSync(new URL('../ui/script.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'cjs' }).code;

test('a held key presses the delete button once', () => {
  const listeners = {};
  let clicks = 0;
  const button = { id: 'delete_txt2img', nodeName: 'BUTTON', click: () => { clicks += 1; } };
  const tab = { style: {}, querySelector: (selector) => (selector === 'button[id^=delete_]' ? button : null) };
  const document = {
    addEventListener: (name, callback) => { listeners[name] = callback; },
    getElementsByTagName: () => ({ item: () => null }),
    querySelector: () => tab,
    querySelectorAll: () => [tab],
  };
  vm.runInNewContext(scriptCode, { module: { exports: {} }, window: {}, document, require: () => ({ log() {}, debug() {}, error() {}, timer() {} }) });
  const press = (key, state) => {
    let prevented = false;
    listeners.keydown({ key, ctrlKey: false, repeat: false, target: {}, preventDefault: () => { prevented = true; }, ...state });
    return prevented;
  };
  assert.equal(press('d', { ctrlKey: true }), true);
  assert.equal(clicks, 1);
  for (let i = 0; i < 3; i++) assert.equal(press('d', { ctrlKey: true, repeat: true }), true); // the browser has its own action for the key
  assert.equal(clicks, 1);
  assert.equal(press('d', { ctrlKey: true }), true);
  assert.equal(clicks, 2);
  assert.equal(press('Enter', { target: button }), false); // the browser clicks the button in focus
  assert.equal(press('Enter', { target: button, repeat: true }), true);
  assert.equal(press('Enter', { repeat: true }), false);
});
