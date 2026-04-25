// ==UserScript==
// @name         DLsite 漫画音声下载器
// @namespace    http://tampermonkey.net/
// @version      1.2
// @description  下载DLsite漫画音声(VoiceComic)的所有音频并打包为ZIP
// @match        https://play.dlsite.com/*
// @grant        GM_xmlhttpRequest
// @connect      play.dl.dlsite.com
// @connect      play.dlsite.com
// @run-at       document-start
// ==/UserScript==

(function () {
    'use strict';

    const LOG = '[音声DL]';

    // ======================== 状态 ========================
    let state = newState();
    function newState() {
        return {
            audioBaseUrl: null, queryParams: null, totalPages: null,
            workTitle: '', rjCode: '', isDownloading: false,
        };
    }

    // ======================== CRC32 ========================
    const crcTbl = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
        let c = i; for (let j = 0; j < 8; j++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
        crcTbl[i] = c;
    }
    function crc32(buf) {
        let c = 0xFFFFFFFF;
        for (let i = 0; i < buf.length; i++) c = crcTbl[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
        return (c ^ 0xFFFFFFFF) >>> 0;
    }

    // ======================== ZIP 打包 ========================
    function buildZip(files) {
        // files: [{name:string, data:Uint8Array}]
        const enc = new TextEncoder();
        const parts = [];
        const cdParts = [];
        let offset = 0;
        const UTF8_FLAG = 0x0800; // bit 11: UTF-8 文件名

        for (const f of files) {
            const nb = enc.encode(f.name);
            const crc = crc32(f.data);
            const sz = f.data.byteLength;

            // === Local File Header (30 bytes + name) ===
            const lh = new DataView(new ArrayBuffer(30));
            lh.setUint32(0, 0x04034b50, true);  // 签名
            lh.setUint16(4, 20, true);           // 版本
            lh.setUint16(6, UTF8_FLAG, true);    // 通用标志: UTF-8
            lh.setUint16(8, 0, true);            // 压缩: STORE
            lh.setUint32(14, crc, true);         // CRC32
            lh.setUint32(18, sz, true);          // 压缩大小
            lh.setUint32(22, sz, true);          // 原始大小
            lh.setUint16(26, nb.length, true);   // 文件名长度

            parts.push(new Uint8Array(lh.buffer), nb, f.data);

            // === Central Directory Header (46 bytes + name) ===
            const ch = new DataView(new ArrayBuffer(46));
            ch.setUint32(0, 0x02014b50, true);
            ch.setUint16(4, 20, true);
            ch.setUint16(6, 20, true);
            ch.setUint16(8, UTF8_FLAG, true);    // 通用标志: UTF-8
            ch.setUint16(10, 0, true);           // 压缩: STORE
            ch.setUint32(16, crc, true);
            ch.setUint32(20, sz, true);
            ch.setUint32(24, sz, true);
            ch.setUint16(28, nb.length, true);
            ch.setUint32(42, offset, true);      // 本地头偏移

            cdParts.push(new Uint8Array(ch.buffer), nb);
            offset += 30 + nb.length + sz;
        }

        const cdSize = cdParts.reduce((s, p) => s + p.byteLength, 0);

        // === End of Central Directory (22 bytes) ===
        const eocd = new DataView(new ArrayBuffer(22));
        eocd.setUint32(0, 0x06054b50, true);
        eocd.setUint16(8, files.length, true);
        eocd.setUint16(10, files.length, true);
        eocd.setUint32(12, cdSize, true);
        eocd.setUint32(16, offset, true);

        return new Blob([...parts, ...cdParts, new Uint8Array(eocd.buffer)], { type: 'application/zip' });
    }

    // ======================== 工具 ========================
    function gmFetch(url, opts = {}) {
        return new Promise((resolve, reject) => {
            GM_xmlhttpRequest({
                method: opts.method || 'GET', url,
                responseType: opts.responseType || 'arraybuffer',
                timeout: opts.timeout || 60000,
                onload: r => resolve(r),
                onerror: () => reject(new Error('网络错误')),
                ontimeout: () => reject(new Error('超时')),
            });
        });
    }
    function pad(n) { return String(n).padStart(4, '0'); }
    function audioUrl(pg) { return `${state.audioBaseUrl}/${pad(pg)}.mp4?${state.queryParams}`; }

    // ======================== 网络拦截 ========================
    const _fetch = window.fetch;
    window.fetch = function (...a) {
        try { captureAudio(typeof a[0] === 'string' ? a[0] : a[0]?.url); } catch {}
        return _fetch.apply(this, a);
    };
    const _xhrOpen = XMLHttpRequest.prototype.open;
    XMLHttpRequest.prototype.open = function (m, url, ...r) {
        if (url) this.addEventListener('load', () => { try { captureAudio(url); } catch {} }, { once: true });
        return _xhrOpen.call(this, m, url, ...r);
    };

    function captureAudio(url) {
        if (!url || state.audioBaseUrl) return;
        const m = url.match(/^(https?:\/\/.+\/audio)\/(\d{4})\.mp4\?(.+)$/);
        if (m) {
            state.audioBaseUrl = m[1];
            state.queryParams = m[3];
            console.log(LOG, '✅ 捕获音频基址:', m[1]);
            updateBtn();
        }
    }

    // ======================== 页数检测 ========================
    async function pageExists(pg) {
        try {
            const r = await gmFetch(audioUrl(pg), { method: 'HEAD', timeout: 10000 });
            return r.status >= 200 && r.status < 400;
        } catch { return false; }
    }
    async function detectPages() {
        updateBtn('检测页数...');
        if (!(await pageExists(1))) return null;
        let lo = 1, hi = 2;
        while (await pageExists(hi)) { lo = hi; hi *= 2; if (hi > 500) break; }
        while (lo < hi) { const m = Math.ceil((lo + hi) / 2); (await pageExists(m)) ? lo = m : hi = m - 1; }
        console.log(LOG, '✅ 总页数:', lo);
        return lo;
    }

    // ======================== 标题 ========================
    function extractInfo() {
        const rj = location.pathname.match(/RJ\d+/i);
        state.rjCode = rj ? rj[0] : 'unknown';
        const pm = location.pathname.match(/viewer\/(.+)/);
        if (pm) {
            let n = decodeURIComponent(pm[1]).replace(/^\//, '').replace(/\.voicecomic[_v0-9]*$/i, '');
            state.workTitle = n || state.rjCode;
        } else {
            state.workTitle = state.rjCode;
        }
    }

    // ======================== 下载 ========================
    async function startDownload() {
        if (state.isDownloading) return;
        if (!state.audioBaseUrl) { alert('⚠️ 尚未捕获音频URL，请先翻页让页面加载音频'); return; }
        state.isDownloading = true;

        if (!state.totalPages) {
            state.totalPages = await detectPages();
            if (!state.totalPages) {
                const v = prompt('无法自动检测页数，请输入总页数：');
                if (!v || isNaN(parseInt(v))) { state.isDownloading = false; updateBtn(); return; }
                state.totalPages = parseInt(v);
            }
        }

        const total = state.totalPages;
        const files = [];
        console.log(LOG, `开始下载 ${total} 个音频...`);

        // 使用纯ASCII文件夹名避免编码问题
        const folderName = state.rjCode;

        for (let i = 1; i <= total; i++) {
            updateBtn(`下载 ${i}/${total}`);
            let ok = false;
            for (let retry = 0; retry < 3 && !ok; retry++) {
                try {
                    const r = await gmFetch(audioUrl(i));
                    if (r.status >= 200 && r.status < 300 && r.response) {
                        const data = new Uint8Array(r.response);
                        if (data.byteLength > 100) {
                            files.push({ name: `${folderName}/${pad(i)}.mp4`, data });
                            console.log(LOG, `✅ ${pad(i)}.mp4 (${(data.byteLength / 1024).toFixed(0)}KB)`);
                            ok = true;
                        } else {
                            console.warn(LOG, `${pad(i)}.mp4 数据异常 size=${data.byteLength}`);
                        }
                    } else {
                        console.warn(LOG, `${pad(i)}.mp4 HTTP ${r.status}`);
                    }
                } catch (e) {
                    console.warn(LOG, `${pad(i)}.mp4 重试${retry + 1}:`, e.message);
                    await new Promise(r => setTimeout(r, 1500 * (retry + 1)));
                }
            }
            if (!ok) console.error(LOG, `❌ ${pad(i)}.mp4 最终失败`);
        }

        if (files.length === 0) {
            alert('❌ 没有成功下载任何文件，请检查控制台日志');
            state.isDownloading = false; updateBtn(); return;
        }

        // 打包
        updateBtn(`打包 ${files.length} 个文件...`);
        console.log(LOG, `打包 ${files.length} 个文件...`);

        const blob = buildZip(files);
        console.log(LOG, `✅ ZIP 大小: ${(blob.size / 1024 / 1024).toFixed(1)}MB`);

        // 下载
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `${state.rjCode}_${state.workTitle}.zip`;
        document.body.appendChild(a);
        a.click();
        setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 10000);

        state.isDownloading = false;
        updateBtn('✅ 完成!');
        setTimeout(() => updateBtn(), 5000);
    }

    // ======================== UI ========================
    let btn = null;

    function createBtn() {
        if (btn) return;
        btn = document.createElement('div');
        btn.id = 'vc-dl-btn';
        Object.assign(btn.style, {
            position: 'fixed', left: '16px', bottom: '16px', zIndex: '999999',
            padding: '10px 18px', borderRadius: '8px',
            background: 'linear-gradient(135deg, #667eea, #764ba2)',
            color: '#fff', fontFamily: '"Segoe UI","Microsoft YaHei",sans-serif',
            fontSize: '14px', fontWeight: '600', cursor: 'pointer',
            boxShadow: '0 4px 15px rgba(102,126,234,0.4)',
            transition: 'all 0.3s', userSelect: 'none',
        });
        btn.onmouseenter = () => { if (!state.isDownloading) btn.style.transform = 'translateY(-2px) scale(1.05)'; };
        btn.onmouseleave = () => { btn.style.transform = ''; };
        btn.onclick = startDownload;
        document.body.appendChild(btn);
        updateBtn();
    }

    function removeBtn() {
        if (btn) { btn.remove(); btn = null; }
    }

    function updateBtn(text) {
        if (!btn) return;
        btn.textContent = text || (state.audioBaseUrl ? '🎵 下载音声' : '🎵 等待加载...');
        btn.style.opacity = state.audioBaseUrl ? '1' : '0.7';
    }

    // ======================== SPA 路由监听 ========================
    function isVoiceComicPage() {
        return /\/work\/RJ\d+\/viewer\/.+voicecomic/i.test(location.href);
    }

    let lastUrl = '';
    let perfTimer = null;

    function onUrlChange() {
        const cur = location.href;
        if (cur === lastUrl) return;
        lastUrl = cur;

        // 清理旧状态
        if (perfTimer) { clearInterval(perfTimer); perfTimer = null; }

        if (isVoiceComicPage()) {
            console.log(LOG, '📖 检测到漫画音声页面');
            state = newState();
            extractInfo();

            // 清除 performance 缓冲区中的旧条目，避免捕获到上一个作品的音频URL
            try { performance.clearResourceTimings(); } catch {}
            // 记录切换时间戳，仅接受此后的 performance entries
            const switchTime = performance.now();

            waitForBody(() => {
                createBtn();
                // 定时扫描 performance entries 捕获音频URL
                perfTimer = setInterval(() => {
                    if (state.audioBaseUrl) { clearInterval(perfTimer); perfTimer = null; return; }
                    for (const e of performance.getEntries()) {
                        // 仅处理页面切换后产生的资源请求
                        if (e.startTime < switchTime) continue;
                        captureAudio(e.name);
                        if (state.audioBaseUrl) break;
                    }
                }, 2000);
                setTimeout(() => { if (perfTimer) clearInterval(perfTimer); }, 60000);
            });
        } else {
            removeBtn();
        }
    }

    function waitForBody(fn) {
        if (document.body) { fn(); return; }
        const obs = new MutationObserver(() => {
            if (document.body) { obs.disconnect(); fn(); }
        });
        obs.observe(document.documentElement, { childList: true });
    }

    // 监听 SPA 路由变化
    setInterval(onUrlChange, 1000);

    // 也监听 popstate 和 hashchange
    window.addEventListener('popstate', () => setTimeout(onUrlChange, 200));
    window.addEventListener('hashchange', () => setTimeout(onUrlChange, 200));

    // 拦截 pushState/replaceState
    for (const method of ['pushState', 'replaceState']) {
        const orig = history[method];
        history[method] = function (...args) {
            const ret = orig.apply(this, args);
            setTimeout(onUrlChange, 200);
            return ret;
        };
    }

    // 首次检测
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', onUrlChange);
    } else {
        onUrlChange();
    }
})();
