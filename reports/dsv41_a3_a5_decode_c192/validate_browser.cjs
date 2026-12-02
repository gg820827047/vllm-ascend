const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {createHash} = require('node:crypto');

(async () => {
  const targets = await (await fetch('http://127.0.0.1:19227/json/list')).json();
  const ws = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {ws.addEventListener('open', resolve, {once: true});ws.addEventListener('error', reject, {once: true});});
  const pending = new Map(), errors = [];
  let sequence = 0;
  ws.addEventListener('message', e => {
    const message = JSON.parse(e.data);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params);
    if (message.id) {const request = pending.get(message.id);pending.delete(message.id);message.error ? request.reject(message.error) : request.resolve(message.result);}
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {const id = ++sequence;pending.set(id, {resolve, reject});ws.send(JSON.stringify({id, method, params}));});
  const evaluate = async expression => {
    const r = await send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  try {
    await send('Runtime.enable');await send('Page.enable');
    await send('Emulation.setDeviceMetricsOverride', {width: 1500, height: 1000, deviceScaleFactor: 1, mobile: false});
    await send('Page.navigate', {url: pathToFileURL(path.join(__dirname, 'report.html')).href});
    for (let i = 0; i < 100; i++) {if (await evaluate("document.querySelectorAll('#summary-table tbody tr').length===15")) break;await new Promise(r => setTimeout(r, 100));}
    await evaluate("document.documentElement.style.scrollBehavior='auto';true");
    const brief = await evaluate(`(()=>{const rows=[...document.querySelectorAll('#summary-table tbody tr')];const totals=[...document.querySelectorAll('#summary-table tfoot tr')].map(r=>Number(r.cells[1].textContent));return {rows:rows.length,sum:rows.reduce((s,r)=>s+Number(r.cells[1].textContent),0),a5Sum:rows.reduce((s,r)=>s+Number(r.cells[2].dataset.ms),0),a5Device:Number(document.querySelector("#summary-table tfoot tr").cells[2].textContent),first:rows.slice(0,5).map(r=>r.dataset.module),device:totals[0],prefix:totals[1],span:totals[2],historical:document.body.textContent.includes('旧A3')||document.body.textContent.includes('old_a3'),overflow:document.documentElement.scrollWidth>innerWidth}})()`);
    assert.equal(brief.rows, 15);assert.ok(Math.abs(brief.sum-brief.device)<0.01);assert.ok(Math.abs(brief.a5Sum-brief.a5Device)<0.01);assert.deepEqual(brief.first,["routed","projection","indexer","hc","communication"]);assert.ok(Math.abs(brief.prefix+brief.device-brief.span)<0.01);assert.equal(brief.historical, false);assert.equal(brief.overflow, false);
    let shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-desktop.png'), Buffer.from(shot.data, 'base64'));
    await evaluate("document.getElementById('modules').scrollIntoView({block:'start'});true");
    shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-modules.png'), Buffer.from(shot.data, 'base64'));
    await send('Emulation.setDeviceMetricsOverride', {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
    await evaluate('window.scrollTo(0,0);new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))');
    const mobile = await evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth})');
    assert.equal(mobile.width, 390);assert.equal(mobile.overflow, false);
    shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-mobile.png'), Buffer.from(shot.data, 'base64'));
    await send('Emulation.setDeviceMetricsOverride', {width: 1500, height: 1000, deviceScaleFactor: 1, mobile: false});
    await send('Page.navigate', {url: pathToFileURL(path.join(__dirname, 'details.html')).href});
    for (let i = 0; i < 100; i++) {if (await evaluate('window.reportReady===true')) break;await new Promise(r => setTimeout(r, 100));}
    assert.equal(await evaluate('window.reportReady'), true);
    await evaluate("document.documentElement.style.scrollBehavior='auto';true");
    const scopes = [];
    for (const p of ['target', 'draft', 'full']) {
      const values = await evaluate(`(()=>{$('scope').value=${JSON.stringify(p)};renderModules();return keys.map(k=>({sample:k,wall:duration(D.samples[k],$('scope').value),sum:Object.values(budget(D.samples[k],$('scope').value)).reduce((s,v)=>s+v,0)}))})()`);
      for (const r of values) assert.ok(Math.abs(r.wall - r.sum) < 1e-9);
      scopes.push({scope: p, values});
    }
    const facts = await evaluate(`({samples:keys.length,shapes:$('shape-summary').children.length,proofs:$('shape-proof').children.length,priorities:$('actions-body').children.length,outsideRows:$('outside-time').children.length,hasConcreteActions:$('framework-work').children.length===6&&$('framework-work').textContent.includes('enable_static_kernel'),fusionRows:$('fusion-detail').children.length,workTiers:D.roadmap.work_items.map(r=>r.tier),missingAnchors:[...document.querySelectorAll('a[href^="#"]')].map(a=>a.getAttribute('href').slice(1)).filter(id=>!document.getElementById(id)),overflow:document.documentElement.scrollWidth>innerWidth})`);
    assert.equal(facts.samples, 3);assert.equal(facts.shapes, 3);assert.equal(facts.proofs, 8);assert.equal(facts.priorities, 10);assert.equal(facts.outsideRows, 6);assert.equal(facts.hasConcreteActions,true);assert.equal(facts.fusionRows,6);assert.deepEqual(facts.workTiers,[1,1,1,2,2,3]);assert.deepEqual(facts.missingAnchors, []);assert.equal(facts.overflow, false);
    assert.equal(await evaluate("document.body.textContent.includes('旧A3')||('old_a3' in D.samples)"), false);
    await evaluate(`$('shape-worker').value='a3_dp16';renderShapes();true`);
    assert.ok((await evaluate(`$('shape-proof').textContent`)).includes('[7,8192]'));
    await evaluate(`$('op-filter').value='GroupedMatmulSwigluQuant';renderOps();true`);
    assert.equal(await evaluate(`$('ops-body').children.length`), 1);
    await evaluate(`$('op-filter').value='';renderOps();$('scope').value='target';renderModules();window.scrollTo(0,0);true`);
    shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-details.png'), Buffer.from(shot.data, 'base64'));
    assert.deepEqual(errors, []);
    const htmlSha256 = createHash('sha256').update(fs.readFileSync(path.join(__dirname, 'report.html'))).digest('hex');
    const detailsSha256 = createHash('sha256').update(fs.readFileSync(path.join(__dirname, 'details.html'))).digest('hex');
    const result = {passed: true, htmlSha256, detailsSha256, brief, scopes, facts, mobile, javascriptErrors: errors};
    fs.writeFileSync(path.join(__dirname, 'browser_validation.json'), JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify({passed: true, facts, mobile, javascriptErrors: errors}));
  } finally {ws.close();}
})().catch(error => {console.error(error);process.exitCode = 1;});
