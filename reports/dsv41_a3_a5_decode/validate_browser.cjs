const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {pathToFileURL} = require('node:url');

(async () => {
  const targets = await (await fetch('http://127.0.0.1:19226/json/list')).json();
  const target = targets.find(t => t.type === 'page');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, {once: true});
    ws.addEventListener('error', reject, {once: true});
  });
  let sequence = 0;
  const pending = new Map(), errors = [];
  ws.addEventListener('message', e => {
    const message = JSON.parse(e.data);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params);
    if (message.id) {
      const request = pending.get(message.id);
      pending.delete(message.id);
      message.error ? request.reject(message.error) : request.resolve(message.result);
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, {resolve, reject});
    ws.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async expression => {
    const response = await send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (response.exceptionDetails) throw Error(JSON.stringify(response.exceptionDetails));
    return response.result.value;
  };
  try {
    await send('Runtime.enable');
    await send('Page.enable');
    await send('Emulation.setDeviceMetricsOverride', {width: 1500, height: 1000, deviceScaleFactor: 1, mobile: false});
    await send('Page.navigate', {url: pathToFileURL(path.join(__dirname, 'report.html')).href});
    for (let iteration = 0; iteration < 100; iteration++) {
      if (await evaluate('window.reportReady === true')) break;
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    assert.equal(await evaluate('window.reportReady'), true);
    await evaluate("document.documentElement.style.scrollBehavior='auto'; true");
    const scopes = [];
    for (const scope of ['target', 'draft', 'full']) {
      const result = await evaluate(`(()=>{
        $('scope').value=${JSON.stringify(scope)}; renderModules();
        return {scope:$('scope').value, a3:Object.values(sums(A,$('scope').value)).reduce((a,b)=>a+b,0),
        a5:Object.values(sums(B,$('scope').value)).reduce((a,b)=>a+b,0),
        a3Boundary:duration(A,$('scope').value),a5Boundary:duration(B,$('scope').value),rows:$('module-body').children.length};
      })()`);
      assert.ok(Math.abs(result.a3 - result.a3Boundary) < 1e-9);
      assert.ok(Math.abs(result.a5 - result.a5Boundary) < 1e-9);
      assert.ok(result.rows > 10);
      scopes.push(result);
    }
    const facts = await evaluate(`({priorities:$('priority-body').children.length,sources:$('sources').querySelectorAll('details').length,
      missingAnchors:[...document.querySelectorAll('a[href^="#"]')].map(a=>a.getAttribute('href').slice(1)).filter(id=>!document.getElementById(id)),
      timestampsExact:typeof A.representative.tasks[0].epoch_start_ns==='string',overflow:document.documentElement.scrollWidth>innerWidth,
      ordered:D.tasks.every((r,i)=>!i||r.reference_gap_ms<=D.tasks[i-1].reference_gap_ms)})`);
    assert.equal(facts.priorities, 13);
    assert.equal(facts.sources, 15);
    assert.deepEqual(facts.missingAnchors, []);
    assert.equal(facts.timestampsExact, true);
    assert.equal(facts.ordered, true);
    assert.equal(facts.overflow, false);
    await evaluate(`$('op-filter').value='GroupedMatmulSwigluQuant';renderOperators();true`);
    assert.equal(await evaluate(`$('operator-body').children.length`), 1);
    await evaluate(`$('op-filter').value='';renderOperators();$('scope').value='target';renderModules();
      $('evidence-phase').value='target';resetView();$('evidence').scrollIntoView({block:'start'});true`);
    const hit = await evaluate(`(()=>{const r=hitRects.filter(r=>r.info.module==='MoE-RoutedExpert').sort((a,b)=>b.w-a.w)[0];
      const box=$('timeline').getBoundingClientRect();return {x:box.x+r.x+Math.min(3,r.w/2),y:box.y+r.y+r.h/2}})()`);
    await send('Input.dispatchMouseEvent', {type: 'mousePressed', button: 'left', clickCount: 1, x: hit.x, y: hit.y});
    await send('Input.dispatchMouseEvent', {type: 'mouseReleased', button: 'left', clickCount: 1, x: hit.x, y: hit.y});
    assert.ok((await evaluate(`$('inspector').textContent`)).includes('epoch_start_ns'));
    await evaluate(`$('evidence-filter').value='GroupedMatmulSwigluQuant';renderEvidence();true`);
    assert.equal(await evaluate(`$('evidence-body').children.length`), 40);
    await evaluate(`$('hardware').value='A5';$('evidence-phase').value='full';$('evidence-filter').value='';resetView();true`);
    assert.ok(await evaluate(`currentSample().representative.tasks.some(t=>t.phase==='foreign')`));
    await evaluate(`$('hardware').value='A3';$('evidence-phase').value='target';resetView();true`);
    let shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-evidence.png'), Buffer.from(shot.data, 'base64'));
    await evaluate('window.scrollTo(0,0);true');
    shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-desktop.png'), Buffer.from(shot.data, 'base64'));
    await send('Emulation.setDeviceMetricsOverride', {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
    await evaluate('window.scrollTo(0,0);drawTimeline();new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))');
    const mobile = await evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth})');
    assert.equal(mobile.width, 390);
    assert.equal(mobile.overflow, false);
    shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: false});
    fs.writeFileSync(path.join(__dirname, 'preview-mobile.png'), Buffer.from(shot.data, 'base64'));
    assert.deepEqual(errors, []);
    const htmlSha256 = createHash('sha256').update(fs.readFileSync(path.join(__dirname, 'report.html'))).digest('hex');
    const result = {passed: true, htmlSha256, scopes, facts, mobile, javascriptErrors: errors};
    fs.writeFileSync(path.join(__dirname, 'browser_validation.json'), JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify(result, null, 2));
  } finally {
    ws.close();
  }
})().catch(error => {console.error(error);process.exitCode = 1;});
