#!/usr/bin/env python3
import io
import hashlib
import json
import math
import os
import tempfile
import traceback
import uuid
from datetime import datetime, timezone

import numpy as np
from flask import Flask, request, jsonify, send_file, send_from_directory
from PIL import Image, PngImagePlugin
from werkzeug.utils import secure_filename

app = Flask(__name__)
APP_DIR = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(APP_DIR, 'uploads')
app.config['REFERENCE_FOLDER'] = os.path.join(APP_DIR, 'references')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REFERENCE_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}
DEFAULT_THRESHOLDS = {
    'brazing_rate_min': 85.0,
    'defect_width_max': 20.0,
    'defect_size_min': 0.4,
    'edge_distance_min': 1.0,
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    html = '''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>焊接品質分析系統</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body { 
                font-family: Arial; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 10px;
                min-height: 100vh;
            }
            .container {
                max-width: 1600px;
                margin: 0 auto;
                display: flex;
                flex-direction: column;
                gap: 10px;
                height: 100vh;
            }
            .upload-section {
                background: white;
                padding: 12px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.2);
                display: flex;
                align-items: center;
                gap: 15px;
                flex-wrap: wrap;
            }
            #fileInput { flex: 1; }
            #sampleId { padding: 5px 10px; border: 1px solid #ddd; border-radius: 5px; }
            select { padding: 6px 10px; border: 1px solid #ddd; border-radius: 5px; }
            button {
                padding: 8px 16px;
                background: #667eea;
                color: white;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-weight: bold;
            }
            button:hover:not(:disabled) { background: #764ba2; }
            button:disabled { opacity: 0.5; cursor: not-allowed; }
            
            .content {
                display: flex;
                gap: 15px;
                flex: 1;
                min-height: 0;
            }
            
            .left-section {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 10px;
                min-height: 0;
            }
            
            .sample-id-display {
                background: white;
                padding: 8px 15px;
                border-radius: 5px;
                font-weight: bold;
                color: #333;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                min-height: 20px;
            }
            
            .canvas-wrapper {
                flex: 1;
                background: white;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.2);
                padding: 10px;
                min-height: 0;
                min-width: 0;
                overflow: auto;
            }
            .canvas-tools { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
            .canvas-viewport { width: 100%; height: calc(100% - 45px); overflow: auto; }
            .simulation-toolbar { display: none; }
            .simulation-view .upload-section { display: none; }
            .simulation-view .simulation-toolbar {
                display: flex; align-items: center; flex-wrap: wrap; gap: 12px;
                background: white; padding: 8px 12px; border-radius: 10px;
            }
            .simulation-view .canvas-tools { margin: 0; flex-wrap: wrap; }
            .simulation-view .canvas-viewport { height: 100%; }
            .simulation-analysis-controls { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
            .simulation-analysis-controls[hidden] { display: none; }
            .simulation-analysis-controls details { position: relative; }
            .simulation-analysis-controls summary {
                padding: 8px 16px; background: #667eea; color: white; border-radius: 5px;
                cursor: pointer; font-weight: bold; list-style: none;
            }
            .simulation-analysis-controls summary::-webkit-details-marker { display: none; }
            #actualAnalysis {
                position: absolute; z-index: 1; right: 0; top: 100%; width: min(400px, 85vw);
                max-height: 60vh; overflow: auto; padding: 12px; background: white;
                box-shadow: 0 2px 10px rgba(0,0,0,0.3); white-space: pre-wrap; overflow-wrap: anywhere;
            }
            canvas {
                display: block;
                border: 1px solid #ddd;
                border-radius: 5px;
                cursor: crosshair;
            }
            
            .results {
                width: 320px;
                background: white;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.2);
                padding: 15px;
                font-size: 13px;
                line-height: 1.6;
                overflow-y: auto;
                flex-shrink: 0;
            }
            
            .result-item {
                margin-bottom: 12px;
                padding: 10px;
                background: #f5f5f5;
                border-radius: 5px;
                border-left: 4px solid #ddd;
            }
            
            .result-item.pass {
                border-left-color: #4caf50;
                background: #e8f5e9;
            }
            
            .result-item.fail {
                border-left-color: #f44336;
                background: #ffebee;
            }
            
            .result-label { font-weight: bold; color: #333; }
            .result-value { color: #666; margin-top: 3px; font-size: 12px; }
            .result-item input, .result-item textarea, .result-item select { width: 100%; margin-top: 4px; padding: 5px; }
            .result-item textarea { min-height: 55px; resize: vertical; }
            .pass { color: #2e7d32; }
            .fail { color: #c62828; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="simulation-toolbar" id="simulationToolbar">
                <strong id="similarityDisplay">模擬圖面載入中...</strong>
                <strong>模擬展示（非實際判定）</strong>
                <div class="simulation-analysis-controls" id="simulationAnalysisControls" hidden>
                    <details><summary>查看實際分析及人工修改</summary><pre id="actualAnalysis"></pre></details>
                    <button id="editAnalysisBtn">編輯或存檔分析結果</button>
                </div>
            </div>
            <div class="upload-section">
                <label>Sample ID:</label>
                <input type="text" id="sampleId" maxlength="100" placeholder="輸入 Sample ID">
                <label for="layerSelect">選擇層別:</label>
                <select id="layerSelect">
                    <option value="SP">SP</option>
                    <option value="T1">T1</option>
                </select>
                <input type="file" id="fileInput" accept="image/png,image/jpeg,image/bmp,image/tiff,.tif,.tiff">
                <button onclick="uploadImage()">上傳圖片</button>
                <button onclick="createReference()" id="referenceBtn" disabled>建立參考圖面</button>
                <button onclick="createReference()" id="referenceBtn" disabled>建立參考圖面（另存新檔）</button>
                <button onclick="overwriteReference()" id="overwriteReferenceBtn" disabled>覆蓋原紀錄</button>
                <button onclick="saveReferenceFile()" id="saveReferenceFileBtn">儲存參考檔</button>
                <button onclick="openReferenceFile()" id="openReferenceFileBtn">打開參考檔</button>
                <button onclick="overwriteReferenceFile()" id="overwriteReferenceFileBtn" disabled>覆寫參考檔</button>
                <input type="file" id="referenceFileInput" accept="image/png,.png" hidden>
                <label for="referenceSelect">參考紀錄:</label>
                <select id="referenceSelect" disabled></select>
                <button onclick="loadReference()" id="loadReferenceBtn" disabled>讀取程式內紀錄</button>
                <button onclick="chooseReferenceFolder()" id="importReferenceBtn">讀取記錄</button>
                <input type="file" id="folderInput" webkitdirectory multiple accept=".png" hidden>
                <select id="importSelect" hidden></select>
                <button onclick="importReference()" id="importFileBtn" hidden>讀取所選檔案</button>
                <button onclick="simulateImage()" id="simulateBtn">模擬出圖</button>
                <button onclick="showReferenceResults()" id="viewReferenceBtn">查看參考資料</button>
                <button onclick="analyzeImage()" id="analyzeBtn" disabled>分析</button>
            </div>
            <div class="content">
                <div class="left-section">
                    <div class="sample-id-display" id="sampleIdDisplay">-</div>
                </div>
                <div class="canvas-wrapper">
                    <div class="canvas-tools">
                        <button onclick="changeZoom(1 / 1.25)">縮小 −</button>
                        <button onclick="changeZoom(1.25)">放大 ＋</button>
                        <button onclick="fitImage()">符合視窗</button>
                        <button id="deleteRegionsBtn" onclick="deleteRegions()" disabled>刪除框選框</button>
                        <button id="restoreRegionsBtn" onclick="restoreRegions()" disabled>重新建立框選框</button>
                        <label for="weldMode">焊接面:</label>
                        <select id="weldMode" onchange="changeWeldMode()">
                            <option value="legacy">舊版兩框</option>
                            <option value="single">單一封閉線</option>
                            <option value="separate">兩個獨立封閉線</option>
                            <option value="ring">兩線之間（環狀）</option>
                        </select>
                        <button id="drawSampleBtn" onclick="startBoundary('sample')" disabled>畫樣品面</button>
                        <button id="drawWeld1Btn" onclick="startBoundary(0)" disabled>畫焊接線 1 / 外線</button>
                        <button id="drawWeld2Btn" onclick="startBoundary(1)" disabled>畫焊接線 2 / 內線</button>
                        <button id="finishBoundaryBtn" onclick="finishBoundary()" disabled>閉合線</button>
                        <button id="cancelBoundaryBtn" onclick="cancelBoundary()" disabled>取消畫線</button>
                        <span id="zoomLevel">100%</span>
                        <span>拖曳端點調整，雙擊邊線新增端點，拖曳區域移動</span>
                    </div>
                    <div class="canvas-viewport" id="viewport"><canvas id="canvas"></canvas></div>
                </div>
                <div class="results" id="results">等待圖片上傳...</div>
            </div>
        </div>
        <script>
            const canvas = document.getElementById('canvas');
            const ctx = canvas.getContext('2d');
            let img = null;
            let filepath = '';
            let regions = [];
            let weldMode = 'legacy';
            let sampleRegion = null;
            let boundaryDraft = null;
            let drag = null;
            let displayScale = 1;
            let currentAnalysis = null;
            let analysisDirty = false;
            let simulationThresholds = null;
            let simulatedRate = null;
            let regionRevision = 0;
            let imageLoadRevision = 0;
            let referenceListRevision = 0;
            let loadedSource = null;
            const viewport = document.getElementById('viewport');
            const params = new URLSearchParams(window.location.search);
            const simulationFile = params.get('simulation');
            const regionStorageKey = simulationFile ? 'simulationRects:' + simulationFile : 'savedRects';

            if (simulationFile) {
                document.body.classList.add('simulation-view');
                document.title = '模擬圖面分析';
                document.getElementById('sampleIdDisplay').textContent = 'Sample ID: 載入中...';
                const simulationToolbar = document.getElementById('simulationToolbar');
                simulationToolbar.appendChild(document.querySelector('.canvas-tools'));
                simulationToolbar.appendChild(document.getElementById('analyzeBtn'));
                for (const id of ['sampleId', 'fileInput', 'layerSelect', 'referenceBtn', 'overwriteReferenceBtn', 'saveReferenceFileBtn', 'openReferenceFileBtn', 'overwriteReferenceFileBtn', 'importReferenceBtn', 'simulateBtn', 'viewReferenceBtn', 'referenceSelect', 'loadReferenceBtn']) {
                    document.getElementById(id).disabled = true;
                }
                document.querySelector('button[onclick="uploadImage()"]').disabled = true;
                fetch('/simulation/' + encodeURIComponent(simulationFile))
                    .then(r => r.json().then(d => {
                        if (!r.ok) throw new Error(d.error || '模擬圖面載入失敗');
                        return d;
                    }))
                    .then(d => {
                        simulationThresholds = d.thresholds;
                        simulatedRate = d.simulated_rate;
                        const image = new Image();
                        image.onload = () => {
                            filepath = d.filepath;
                            img = image;
                            const hasSavedRects = loadRects();
                            setupCanvas(hasSavedRects ? null : d.regions, hasSavedRects && regions.length === 0);
                            document.getElementById('sampleIdDisplay').textContent = 'Sample ID: ' + (d.sample_id || 'N/A');
                            document.getElementById('similarityDisplay').textContent =
                                d.weld_similarity === null ? '舊版模擬圖面｜全圖 RGB 近似度: ' + d.similarity.toFixed(2) + '%' :
                                '模擬圖面｜焊接區: ' + d.weld_similarity.toFixed(2) +
                                '%｜非焊接區: ' + (d.background_similarity === null ? '無' : d.background_similarity.toFixed(2) + '%');
                            loadSavedAnalysis('模擬圖面已載入，可獨立縮放、調整區域及分析');
                        };
                        image.onerror = () => {
                            document.getElementById('results').textContent = '模擬圖面載入失敗';
                        };
                        image.src = d.preview_url;
                    })
                    .catch(e => { document.getElementById('results').textContent = e.message; });
            } else {
                document.getElementById('layerSelect').addEventListener('change', () => refreshReferenceStatus());
                refreshReferenceStatus();
            }
            
            function loadRects() {
                const saved = localStorage.getItem(regionStorageKey);
                regions = [];
                weldMode = 'legacy';
                sampleRegion = null;
                if (saved) {
                    try {
                        const parsed = JSON.parse(saved);
                        if (Array.isArray(parsed) && (parsed.length === 0 || parsed.length === 2)) {
                            weldMode = 'legacy';
                            sampleRegion = null;
                            regions = parsed.map(toPolygon);
                            return true;
                        }
                        if (parsed && ['single', 'separate', 'ring'].includes(parsed.mode) && Array.isArray(parsed.weld)) {
                            weldMode = parsed.mode;
                            sampleRegion = parsed.sample ? toPolygon(parsed.sample) : null;
                            regions = parsed.weld.map(toPolygon);
                            return true;
                        }
                    } catch (e) { console.error('讀取選取區域失敗:', e); }
                }
                return false;
            }
            
            function saveRects() {
                localStorage.setItem(regionStorageKey, JSON.stringify(weldMode === 'legacy' ? regions :
                    {mode: weldMode, weld: regions, sample: sampleRegion}));
            }

            function toPolygon(region) {
                if (region.points) return region;
                const {x, y, w, h} = region;
                return {points: [{x, y}, {x: x+w, y}, {x: x+w, y: y+h}, {x, y: y+h}]};
            }
            
            function uploadImage() {
                if (analysisDirty && !confirm('目前修改尚未存檔，確定要上傳其他圖片？')) return;
                const file = document.getElementById('fileInput').files[0];
                if (!file) { alert('請選擇圖片'); return; }
                const loadRevision = ++imageLoadRevision;
                
                const sampleId = document.getElementById('sampleId').value || 'N/A';
                document.getElementById('sampleIdDisplay').textContent = `Sample ID: ${sampleId}`;
                
                const formData = new FormData();
                formData.append('file', file);
                
                fetch('/upload', {method: 'POST', body: formData})
                    .then(r => r.json())
                    .then(d => {
                        if (loadRevision !== imageLoadRevision) return;
                        if (d.error) { alert(d.error); return; }
                        const imgObj = new Image();
                        imgObj.crossOrigin = 'anonymous';
                        imgObj.onload = () => {
                            if (loadRevision !== imageLoadRevision) return;
                            regionRevision++;
                            filepath = d.filepath;
                            img = imgObj;
                            loadedSource = null;
                            boundaryDraft = null;
                            drag = null;
                            currentAnalysis = null;
                            analysisDirty = false;
                            loadRects();
                            resetToDefaults();
                            setupCanvas();
                            drawCanvas();
                            saveRects();
                        };
                        imgObj.onerror = () => alert('圖片載入失敗，請確認檔案格式正確');
                        imgObj.src = d.preview_url;
                    })
                    .catch(e => alert('上傳失敗: ' + e));
            }

            function getImageRegions() {
                return weldMode === 'legacy' ? regions : {mode: weldMode, weld: regions, sample: sampleRegion};
            }

            function refreshReferenceStatus(preferredId = null) {
                const listRevision = ++referenceListRevision;
                const layer = document.getElementById('layerSelect').value;
                const select = document.getElementById('referenceSelect');
                const previousId = preferredId || select.value;
                select.disabled = true;
                for (const id of ['loadReferenceBtn', 'viewReferenceBtn']) {
                    document.getElementById(id).disabled = true;
                }
                fetch(`/reference/${layer}`)
                    .then(r => r.json().then(d => {
                        if (!r.ok) throw new Error(d.error || '參考紀錄查詢失敗');
                        return d;
                    }))
                    .then(d => {
                        if (listRevision !== referenceListRevision ||
                            document.getElementById('layerSelect').value !== layer) return;
                        select.replaceChildren();
                        for (const record of d.records) {
                            const option = document.createElement('option');
                            option.value = record.id;
                            option.textContent = record.name + (record.created_at ?
                                ' (' + new Date(record.created_at).toLocaleString() + ')' : '');
                            select.appendChild(option);
                        }
                        if (d.records.some(record => record.id === previousId)) select.value = previousId;
                        select.disabled = !d.exists;
                        for (const id of ['loadReferenceBtn', 'viewReferenceBtn']) {
                            document.getElementById(id).disabled = !d.exists;
                        }
                    })
                    .catch(e => {
                        if (listRevision === referenceListRevision &&
                            document.getElementById('layerSelect').value === layer) alert(e.message);
                    });
            }

            function applyLoadedRecord(d, image, source) {
                regionRevision++;
                filepath = d.filepath;
                img = image;
                boundaryDraft = null;
                drag = null;
                currentAnalysis = d.analysis;
                analysisDirty = false;
                loadedSource = source;
                document.getElementById('sampleId').value = d.sample_id || '';
                document.getElementById('sampleIdDisplay').textContent = 'Sample ID: ' + (d.sample_id || 'N/A');
                setupCanvas(d.regions);
                saveRects();
                if (currentAnalysis) renderAnalysis('已讀取參考紀錄：' + source.name);
                else document.getElementById('results').textContent = '已讀取參考紀錄，尚無已存分析資料，請分析並存檔';
                updateRegionButtons();
            }

            function loadReference() {
                const layer = document.getElementById('layerSelect').value;
                const referenceId = document.getElementById('referenceSelect').value;
                const loadRevision = ++imageLoadRevision;
                const previousRegionRevision = regionRevision;
                fetch(`/reference/${layer}/load`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({reference_id: referenceId})
                })
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '讀取紀錄失敗');
                    return d;
                }))
                .then(d => {
                    const image = new Image();
                    image.onload = () => {
                        if (loadRevision !== imageLoadRevision ||
                            document.getElementById('layerSelect').value !== layer ||
                            document.getElementById('referenceSelect').value !== referenceId) return;
                        if (regionRevision !== previousRegionRevision) {
                            alert('載入期間框選已變更，請重新讀取紀錄');
                            return;
                        }
                        if (analysisDirty && !confirm('讀取將取代目前未存檔的修改，確定繼續？')) return;
                        applyLoadedRecord(d, image, {kind: 'internal', layer, id: referenceId, name: d.name});
                    };
                    image.onerror = () => alert('參考圖面載入失敗');
                    image.src = d.preview_url;
                })
                .catch(e => alert(e.message));
            }

            function chooseReferenceFolder() {
                if (analysisDirty && !confirm('目前修改尚未存檔，讀取記錄會取代目前內容。繼續？')) return;
                document.getElementById('folderInput').value = '';
                document.getElementById('folderInput').click();
            }

            document.getElementById('folderInput').addEventListener('change', e => {
                const files = Array.from(e.target.files).filter(file => file.name.toLowerCase().endsWith('.png'))
                    .sort((a, b) => a.name.localeCompare(b.name, 'zh-Hant'));
                const select = document.getElementById('importSelect');
                select.replaceChildren();
                if (!files.length) {
                    select.hidden = true;
                    document.getElementById('importFileBtn').hidden = true;
                    alert('所選資料夾中沒有 PNG 參考圖面');
                    return;
                }
                for (const file of files) {
                    const option = document.createElement('option');
                    option.value = file.name;
                    option.textContent = file.name;
                    select.appendChild(option);
                }
                select.hidden = false;
                document.getElementById('importFileBtn').hidden = false;
                window.importCandidates = files;
            });

            function importReference() {
                if (analysisDirty && !confirm('讀取將取代目前未存檔的修改，確定繼續？')) return;
                const name = document.getElementById('importSelect').value;
                const file = (window.importCandidates || []).find(candidate => candidate.name === name);
                const layer = document.getElementById('layerSelect').value;
                if (!file) { alert('請先選取資料夾中的檔案'); return; }
                const loadRevision = ++imageLoadRevision;
                const previousRegionRevision = regionRevision;
                const formData = new FormData();
                formData.append('file', file);
                fetch(`/reference/${layer}/import`, {method: 'POST', body: formData})
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '讀取參考圖面失敗');
                    return d;
                }))
                .then(d => {
                    const image = new Image();
                    image.onload = () => {
                        if (loadRevision !== imageLoadRevision || regionRevision !== previousRegionRevision) return;
                        applyLoadedRecord(d, image, {kind: 'external', layer, name: d.name || file.name});
                    };
                    image.onerror = () => alert('參考圖面載入失敗');
                    image.src = d.preview_url;
                })
                .catch(e => alert(e.message));
            }

            async function fetchReferenceFile(name) {
                const response = await fetch('/reference/export', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        filepath: filepath,
                        regions: getImageRegions(),
                        sample_id: document.getElementById('sampleId').value.trim() || 'N/A',
                        name: name
                    })
                });
                if (!response.ok) {
                    const d = await response.json();
                    throw new Error(d.error || '匯出參考檔失敗');
                }
                return await response.blob();
            }

            function referenceFileProblem() {
                if (!img || !filepath) return '請先上傳圖片';
                if (!regionsReady()) return '請先完成樣品面和焊接面設定';
                if (analysisDirty) return '分析結果已修改，請先存檔再儲存參考檔';
                return null;
            }

            function chooseFileFromInput(id) {
                return new Promise((resolve, reject) => {
                    const input = document.getElementById(id);
                    input.value = '';
                    input.onchange = () => {
                        input.onchange = null;
                        if (input.files[0]) resolve(input.files[0]);
                        else reject(new DOMException('未選取檔案', 'AbortError'));
                    };
                    input.click();
                });
            }

            async function saveReferenceFile() {
                const problem = referenceFileProblem();
                if (problem) { alert(problem); return; }
                try {
                    let handle = null, name;
                    if (window.showSaveFilePicker) {
                        handle = await showSaveFilePicker({
                            suggestedName: 'reference.png',
                            types: [{description: '參考圖面 PNG', accept: {'image/png': ['.png']}}]
                        });
                        name = handle.name.replace(/[.]png$/i, '');
                    } else {
                        name = prompt('請輸入參考圖面名稱（1 至 100 字）');
                        if (name === null) return;
                        name = name.trim();
                    }
                    if (!name || name.length > 100) { alert('請輸入 1 至 100 字的名稱'); return; }
                    const blob = await fetchReferenceFile(name);
                    if (handle) {
                        const writable = await handle.createWritable();
                        await writable.write(blob);
                        await writable.close();
                        loadedSource = {kind: 'file', layer: document.getElementById('layerSelect').value, name, handle};
                    } else {
                        const link = document.createElement('a');
                        link.href = URL.createObjectURL(blob);
                        link.download = name + '.png';
                        link.click();
                        URL.revokeObjectURL(link.href);
                        loadedSource = {kind: 'file', layer: document.getElementById('layerSelect').value, name, handle: null};
                    }
                    updateRegionButtons();
                    alert('已儲存參考檔：' + name);
                } catch (e) {
                    if (e.name !== 'AbortError') alert(e.message);
                }
            }

            async function openReferenceFile() {
                if (analysisDirty && !confirm('目前修改尚未存檔，打開參考檔會取代目前內容。繼續？')) return;
                let handle = null, file;
                try {
                    if (window.showOpenFilePicker) {
                        [handle] = await showOpenFilePicker({
                            types: [{description: '參考圖面 PNG', accept: {'image/png': ['.png']}}],
                            multiple: false
                        });
                        file = await handle.getFile();
                    } else {
                        file = await chooseFileFromInput('referenceFileInput');
                    }
                } catch (e) {
                    if (e.name !== 'AbortError') alert(e.message);
                    return;
                }
                await loadReferenceFileObject(file, handle);
            }

            async function loadReferenceFileObject(file, handle) {
                const layer = document.getElementById('layerSelect').value;
                const loadRevision = ++imageLoadRevision;
                const formData = new FormData();
                formData.append('file', file);
                try {
                    const response = await fetch(`/reference/${layer}/import`, {method: 'POST', body: formData});
                    const d = await response.json();
                    if (!response.ok) throw new Error(d.error || '打開參考檔失敗');
                    const image = new Image();
                    await new Promise((resolve, reject) => {
                        image.onload = resolve;
                        image.onerror = () => reject(new Error('參考圖面載入失敗'));
                        image.src = d.preview_url;
                    });
                    if (loadRevision !== imageLoadRevision) return;
                    applyLoadedRecord(d, image, {
                        kind: 'file', layer, handle,
                        name: d.name || file.name.replace(/[.]png$/i, '')
                    });
                } catch (e) {
                    alert(e.message);
                }
            }

            async function overwriteReferenceFile() {
                if (!loadedSource || loadedSource.kind !== 'file' || !loadedSource.handle) {
                    alert('請先打開參考檔；若要另存新檔，請使用「儲存參考檔」');
                    return;
                }
                const problem = referenceFileProblem();
                if (problem) { alert(problem); return; }
                if (!confirm(`確定要覆寫檔案「${loadedSource.handle.name}」？`)) return;
                try {
                    const handle = loadedSource.handle;
                    if (await handle.queryPermission({mode: 'readwrite'}) !== 'granted') {
                        await handle.requestPermission({mode: 'readwrite'});
                    }
                    const blob = await fetchReferenceFile(loadedSource.name);
                    const writable = await handle.createWritable();
                    await writable.write(blob);
                    await writable.close();
                    alert('已覆寫參考檔：' + handle.name);
                } catch (e) {
                    alert(e.message);
                }
            }

            function overwriteReference() {
                if (!loadedSource || loadedSource.kind !== 'internal') {
                    alert('外部資料夾匯入的紀錄請使用「建立參考圖面（另存新檔）」');
                    return;
                }
                const layer = document.getElementById('layerSelect').value;
                if (layer !== loadedSource.layer) { alert('層別已變更，請切換回原層別後再覆蓋'); return; }
                if (analysisDirty) { alert('分析結果已修改，請先存檔再覆蓋'); return; }
                if (!currentAnalysis || !regionsReady()) { alert('請先分析並存檔後再覆蓋'); return; }
                if (!confirm(`確定要覆蓋程式內的參考紀錄「${loadedSource.name}」？此操作無法復原。`)) return;
                fetch(`/reference/${layer}/overwrite`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        filepath: filepath,
                        reference_id: loadedSource.id,
                        regions: getImageRegions(),
                        sample_id: document.getElementById('sampleId').value.trim() || 'N/A'
                    })
                })
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '覆蓋失敗');
                    return d;
                }))
                .then(d => {
                    refreshReferenceStatus(d.id);
                    alert('已覆蓋參考紀錄：' + (d.name || loadedSource.name));
                })
                .catch(e => alert(e.message));
            }

            function createReference() {
                if (!filepath || !img) {
                    alert('請先上傳圖片');
                    return;
                }
                if (!regionsReady()) {
                    alert('請先完成樣品面和焊接面設定');
                    return;
                }
                if (boundaryDraft) {
                    alert('請先按「閉合線」完成畫線，或按「取消畫線」');
                    return;
                }
                if (analysisDirty) {
                    alert('分析結果已修改，請先存檔再建立參考圖面');
                    return;
                }
                const name = prompt('請輸入圖面名稱（最多 100 字；每次存檔建立新紀錄，不覆蓋舊紀錄）');
                if (name === null) return;
                if (!name.trim() || name.length > 100) {
                    alert('請輸入 1 至 100 字的圖面名稱');
                    return;
                }
                const layer = document.getElementById('layerSelect').value;
                fetch('/reference', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        filepath: filepath,
                        layer: layer,
                        name: name.trim(),
                        regions: getImageRegions(),
                        sample_id: document.getElementById('sampleId').value.trim() || 'N/A'
                    })
                })
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '建立參考圖面失敗');
                    return d;
                }))
                .then(d => {
                    if (document.getElementById('layerSelect').value === layer) refreshReferenceStatus(d.id);
                    alert('參考紀錄已建立：' + d.name + '；圖面、框選位置及已存分析資料已一併保存');
                })
                .catch(e => alert(e.message));
            }

            function showReferenceResults() {
                const layer = document.getElementById('layerSelect').value;
                fetch(`/reference/${layer}?id=` + encodeURIComponent(document.getElementById('referenceSelect').value))
                    .then(r => r.json().then(d => {
                        if (!r.ok) throw new Error(d.error || '參考資料讀取失敗');
                        return d;
                    }))
                    .then(d => {
                        if (!d.exists) { alert('此層別尚未建立參考圖面'); return; }
                        if (!d.analysis) { alert('此參考圖面沒有已存檔的分析資料'); return; }
                        const a = d.analysis;
                        alert('參考圖面已存資料（人工編輯，非自動判定）\\n' +
                            `Rule 1: ${a.edited.normal_percentage}% ${a.edited.condition_1 ? 'PASS' : 'FAIL'}\\n` +
                            `Rule 2: ${a.edited.condition_2 ? 'PASS' : 'FAIL'} ${a.edited.condition_2_details}\\n` +
                            `Rule 3: ${a.edited.condition_3 ? 'PASS' : 'FAIL'} ${a.edited.condition_3_details}\\n\\n` +
                            '模擬判定門檻：' + JSON.stringify(a.thresholds || '尚未設定') + '\\n\\n' +
                            '原始分析結果：\\n' + JSON.stringify(a.original, null, 2));
                    })
                    .catch(e => alert(e.message));
            }

            function simulateImage() {
                const simulationWindow = window.open('about:blank', '_blank', 'popup,width=1400,height=900');
                if (!simulationWindow) {
                    alert('請允許此網站開啟彈出視窗，再按「模擬出圖」');
                    return;
                }
                simulationWindow.document.title = '模擬出圖中';
                simulationWindow.document.body.textContent = '模擬出圖中...';
                simulationWindow.opener = null;
                fetch('/simulate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(Object.assign({
                        layer: document.getElementById('layerSelect').value,
                        reference_id: document.getElementById('referenceSelect').value,
                        sample_id: document.getElementById('sampleId').value.trim() || 'N/A'
                    }, loadedSource && filepath ? {filepath: filepath} : {}))
                })
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '模擬出圖失敗');
                    return d;
                }))
                .then(d => {
                    if (simulationWindow.closed) throw new Error('模擬視窗已關閉，請重新模擬');
                    simulationWindow.location.replace('/?simulation=' + encodeURIComponent(d.filename));
                })
                .catch(e => {
                    simulationWindow.close();
                    alert(e.message);
                });
            }
            
            function updateRegionButtons() {
                const ready = !!img, hasRegions = regionsReady(), drawing = !!boundaryDraft;
                document.getElementById('weldMode').value = weldMode;
                document.getElementById('weldMode').disabled = !ready || drawing;
                document.getElementById('deleteRegionsBtn').disabled = !ready || drawing || (!regions.length && !sampleRegion);
                document.getElementById('restoreRegionsBtn').disabled = !ready || drawing || regionsReady();
                document.getElementById('drawSampleBtn').disabled = !ready || drawing || weldMode === 'legacy';
                document.getElementById('drawWeld1Btn').disabled = !ready || drawing || weldMode === 'legacy';
                document.getElementById('drawWeld2Btn').disabled = !ready || drawing || !regions[0] || !['separate', 'ring'].includes(weldMode);
                document.getElementById('finishBoundaryBtn').disabled = !drawing || boundaryDraft.points.length < 3;
                document.getElementById('cancelBoundaryBtn').disabled = !drawing;
                document.getElementById('analyzeBtn').disabled = !ready;
                if (!simulationFile) document.getElementById('referenceBtn').disabled = !ready;
                if (!simulationFile) document.getElementById('overwriteReferenceBtn').disabled =
                    !(ready && !drawing && hasRegions && !analysisDirty && currentAnalysis &&
                      loadedSource && loadedSource.kind === 'internal');
                if (!simulationFile) document.getElementById('overwriteReferenceFileBtn').disabled =
                    !(ready && !drawing && hasRegions && !analysisDirty &&
                      loadedSource && loadedSource.kind === 'file' && loadedSource.handle);
            }

            function regionsReady() {
                return weldMode === 'legacy' ? regions.length === 2 :
                    !!sampleRegion && regions.length === (weldMode === 'single' ? 1 : 2) &&
                    !!regions[0] && (weldMode === 'single' || !!regions[1]);
            }

            function invalidateRegions() {
                regionRevision++;
                currentAnalysis = null;
                analysisDirty = false;
                if (simulationFile) document.getElementById('simulationAnalysisControls').hidden = true;
                document.getElementById('results').textContent = '區域已變更，請重新分析';
            }

            function changeWeldMode() {
                const select = document.getElementById('weldMode');
                if (analysisDirty && !confirm('目前分析資料尚未存檔，變更模式會捨棄修改。繼續？')) {
                    select.value = weldMode;
                    return;
                }
                weldMode = select.value;
                regions = [];
                sampleRegion = null;
                invalidateRegions();
                if (img) {
                    resetToDefaults();
                    setupCanvas();
                } else {
                    saveRects();
                    updateRegionButtons();
                }
            }

            function startBoundary(target) {
                if (analysisDirty && !confirm('目前分析資料尚未存檔，重畫邊界將捨棄修改。繼續？')) return;
                regionRevision++;
                boundaryDraft = {target, points: []};
                updateRegionButtons();
                document.getElementById('results').textContent = '依序點選邊界頂點，至少三點後按「閉合線」';
            }

            function finishBoundary() {
                if (!boundaryDraft || boundaryDraft.points.length < 3) return;
                const polygon = {points: boundaryDraft.points};
                if (boundaryDraft.target === 'sample') sampleRegion = polygon;
                else regions[boundaryDraft.target] = polygon;
                boundaryDraft = null;
                invalidateRegions();
                saveRects();
                drawCanvas();
                updateRegionButtons();
            }

            function cancelBoundary() {
                boundaryDraft = null;
                drawCanvas();
                updateRegionButtons();
            }

            function deleteRegions() {
                if (!img || (!regions.length && !sampleRegion)) return;
                if (analysisDirty && !confirm('目前分析資料尚未存檔，刪除框選框會捨棄修改。繼續？')) return;
                regionRevision++;
                regions = [];
                sampleRegion = null;
                drag = null;
                currentAnalysis = null;
                analysisDirty = false;
                saveRects();
                drawCanvas();
                updateRegionButtons();
                if (simulationFile) {
                    document.getElementById('simulationAnalysisControls').hidden = true;
                    document.querySelector('#simulationAnalysisControls details').open = false;
                }
                document.getElementById('results').textContent = '框選框已刪除，請重新建立後再分析';
            }

            function restoreRegions() {
                if (!img || regionsReady()) return;
                regionRevision++;
                resetToDefaults();
                setupCanvas();
                document.getElementById('results').textContent = '框選框已重新建立，請調整後重新分析';
            }

            function defaultGeometry() {
                const w = img.width, h = img.height;
                const rect = (x0, y0, x1, y1) => toPolygon({x: w * x0, y: h * y0, w: w * (x1 - x0), h: h * (y1 - y0)});
                const sample = rect(0.02, 0.02, 0.98, 0.98);
                if (weldMode === 'single') return {weld: [rect(0.25, 0.25, 0.75, 0.75)], sample};
                if (weldMode === 'separate') return {weld: [rect(0.08, 0.25, 0.45, 0.75), rect(0.55, 0.25, 0.92, 0.75)], sample};
                if (weldMode === 'ring') return {weld: [rect(0.15, 0.15, 0.85, 0.85), rect(0.35, 0.35, 0.65, 0.65)], sample};
                return {weld: [rect(0.05, 0.2, 0.45, 0.8), rect(0.55, 0.2, 0.95, 0.8)], sample: null};
            }

            function resetToDefaults() {
                const geometry = defaultGeometry();
                regions = geometry.weld;
                sampleRegion = geometry.sample;
            }

            function validPolygon(region) {
                return !!region && Array.isArray(region.points) && region.points.length >= 3 &&
                    region.points.every(p => Number.isFinite(p.x) && Number.isFinite(p.y) &&
                        p.x >= 0 && p.y >= 0 && p.x <= img.width && p.y <= img.height);
            }

            function setupCanvas(referenceRegions = null, preserveEmpty = false) {
                if (referenceRegions) {
                    weldMode = Array.isArray(referenceRegions) ? 'legacy' : referenceRegions.mode;
                    sampleRegion = Array.isArray(referenceRegions) ? null : toPolygon(referenceRegions.sample);
                    regions = (Array.isArray(referenceRegions) ? referenceRegions : referenceRegions.weld).map(toPolygon);
                }
                const expected = weldMode === 'single' ? 1 : 2;
                const invalid = regions.length !== expected || !regions.every(validPolygon) ||
                    (weldMode !== 'legacy' && !validPolygon(sampleRegion));
                if (!(preserveEmpty && regions.length === 0) && invalid) resetToDefaults();
                saveRects();
                updateRegionButtons();
                fitImage();
            }

            function fitImage() {
                if (!img) return;
                displayScale = Math.min(viewport.clientWidth / img.width, viewport.clientHeight / img.height, 1);
                resizeCanvas();
            }

            function changeZoom(factor) {
                if (!img) return;
                const centerX = (viewport.scrollLeft + viewport.clientWidth / 2) / displayScale;
                const centerY = (viewport.scrollTop + viewport.clientHeight / 2) / displayScale;
                displayScale = Math.max(0.05, Math.min(4, displayScale * factor, 8192 / img.width, 8192 / img.height));
                resizeCanvas();
                viewport.scrollLeft = centerX * displayScale - viewport.clientWidth / 2;
                viewport.scrollTop = centerY * displayScale - viewport.clientHeight / 2;
            }

            function resizeCanvas() {
                canvas.width = Math.max(1, Math.round(img.width * displayScale));
                canvas.height = Math.max(1, Math.round(img.height * displayScale));
                document.getElementById('zoomLevel').textContent = Math.round(displayScale * 100) + '%';
                drawCanvas();
            }

            function drawCanvas() {
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                for (const region of [...regions.filter(Boolean), ...(sampleRegion ? [sampleRegion] : [])]) {
                    ctx.beginPath();
                    region.points.forEach((p, i) => {
                        if (i === 0) ctx.moveTo(p.x * displayScale, p.y * displayScale);
                        else ctx.lineTo(p.x * displayScale, p.y * displayScale);
                    });
                    ctx.closePath();
                    ctx.fillStyle = 'rgba(255, 215, 0, 0.1)';
                    ctx.fill();
                    ctx.strokeStyle = region === sampleRegion ? '#00c6ff' : '#FFD700';
                    ctx.lineWidth = 3;
                    ctx.stroke();
                    for (const p of region.points) {
                        ctx.fillStyle = '#FF0000';
                        ctx.fillRect(p.x * displayScale - 5, p.y * displayScale - 5, 10, 10);
                        ctx.strokeStyle = '#FFFFFF';
                        ctx.lineWidth = 1;
                        ctx.strokeRect(p.x * displayScale - 5, p.y * displayScale - 5, 10, 10);
                    }
                    if (boundaryDraft && boundaryDraft.points.length) {
                        ctx.beginPath();
                        boundaryDraft.points.forEach((p, i) => {
                            if (!i) ctx.moveTo(p.x * displayScale, p.y * displayScale);
                            else ctx.lineTo(p.x * displayScale, p.y * displayScale);
                            ctx.fillStyle = '#ff00ff';
                            ctx.fillRect(p.x * displayScale - 4, p.y * displayScale - 4, 8, 8);
                        });
                        ctx.strokeStyle = '#ff00ff';
                        ctx.lineWidth = 2;
                        ctx.stroke();
                    }
                }
            }

            function mousePoint(e) {
                const box = canvas.getBoundingClientRect();
                return {x: (e.clientX - box.left - canvas.clientLeft) / displayScale,
                        y: (e.clientY - box.top - canvas.clientTop) / displayScale};
            }

            function segmentProjection(p, a, b) {
                const dx = b.x - a.x, dy = b.y - a.y;
                const length = dx * dx + dy * dy;
                const t = length ? Math.max(0, Math.min(1, ((p.x-a.x)*dx + (p.y-a.y)*dy) / length)) : 0;
                const x = a.x + t * dx, y = a.y + t * dy;
                return {x, y, distance: Math.hypot(p.x-x, p.y-y), t};
            }

            function containsPoint(points, p) {
                let inside = false;
                for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
                    const a = points[i], b = points[j];
                    if ((a.y > p.y) !== (b.y > p.y) &&
                        p.x < (b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x) inside = !inside;
                }
                return inside;
            }

            function polygonFor(key) {
                return key === 'sample' ? sampleRegion : regions[key];
            }

            canvas.onpointerdown = e => {
                if (!img || e.button !== 0 || e.detail > 1) return;
                const p = mousePoint(e);
                if (boundaryDraft) {
                    if (boundaryDraft.points.length >= 100) { alert('最多 100 個頂點'); return; }
                    boundaryDraft.points.push({x: Math.max(0, Math.min(img.width, p.x)),
                                               y: Math.max(0, Math.min(img.height, p.y))});
                    drawCanvas();
                    updateRegionButtons();
                    return;
                }
                const targets = [...regions.map((poly, i) => [poly, i]), ...(sampleRegion ? [[sampleRegion, 'sample']] : [])]
                    .filter(([poly]) => poly);
                for (const [poly, key] of targets) {
                    const index = poly.points.findIndex(v => Math.hypot(v.x-p.x, v.y-p.y) <= 10/displayScale);
                    if (index >= 0) {
                        drag = {region: key, index, last: p};
                        canvas.setPointerCapture(e.pointerId);
                        return;
                    }
                }
                for (const [poly, key] of targets) {
                    if (containsPoint(poly.points, p)) {
                        drag = {region: key, index: -1, last: p};
                        canvas.setPointerCapture(e.pointerId);
                        return;
                    }
                }
            };

            canvas.onpointermove = e => {
                if (!drag) return;
                regionRevision++;
                const p = mousePoint(e), points = polygonFor(drag.region).points;
                if (drag.index >= 0) {
                    points[drag.index] = {x: Math.max(0, Math.min(img.width, p.x)),
                                          y: Math.max(0, Math.min(img.height, p.y))};
                } else {
                    const dx = Math.max(-Math.min(...points.map(v => v.x)),
                        Math.min(img.width - Math.max(...points.map(v => v.x)), p.x-drag.last.x));
                    const dy = Math.max(-Math.min(...points.map(v => v.y)),
                        Math.min(img.height - Math.max(...points.map(v => v.y)), p.y-drag.last.y));
                    points.forEach(v => { v.x += dx; v.y += dy; });
                }
                drag.last = p;
                drawCanvas();
            };

            canvas.onpointerup = canvas.onpointercancel = () => {
                if (drag) saveRects();
                drag = null;
            };

            canvas.ondblclick = e => {
                if (!img || boundaryDraft) return;
                const p = mousePoint(e);
                const targets = [...regions.map((poly, i) => [poly, i]), ...(sampleRegion ? [[sampleRegion, 'sample']] : [])]
                    .filter(([poly]) => poly);
                for (const [poly, key] of targets) {
                    const index = poly.points.findIndex(v => Math.hypot(v.x-p.x, v.y-p.y) <= 10/displayScale);
                    if (index < 0) continue;
                    if (poly.points.length <= 3) {
                        alert('每條線至少需要 3 個端點');
                        return;
                    }
                    poly.points.splice(index, 1);
                    regionRevision++;
                    drawCanvas();
                    saveRects();
                    return;
                }
                let closest = null;
                for (const [poly, key] of targets) poly.points.forEach((a, i) => {
                    const projection = segmentProjection(p, a, poly.points[(i+1) % poly.points.length]);
                    if (projection.t > 0.01 && projection.t < 0.99 &&
                        projection.distance <= 10/displayScale && (!closest || projection.distance < closest.distance)) {
                        closest = {...projection, key, i, poly};
                    }
                });
                if (closest) {
                    closest.poly.points.splice(closest.i + 1, 0, {x: closest.x, y: closest.y});
                    drawCanvas();
                    regionRevision++;
                    saveRects();
                }
            };
            
            function analyzeImage() {
                if (!filepath || !img) {
                    alert('請先上傳圖片');
                    return;
                }
                if (!regionsReady()) {
                    alert('請先完成樣品面和焊接面設定');
                    return;
                }
                if (boundaryDraft) {
                    alert('請先按「閉合線」完成畫線，或按「取消畫線」');
                    return;
                }
                if (analysisDirty && !confirm('目前修改尚未存檔，重新分析會捨棄修改。繼續？')) return;
                const analyzedRegions = JSON.parse(JSON.stringify(getImageRegions()));
                const analyzedFile = filepath;
                const analyzedRevision = regionRevision;
                
                document.getElementById('results').innerHTML = '分析中...';
                if (simulationFile) {
                    document.getElementById('simulationAnalysisControls').hidden = true;
                    document.querySelector('#simulationAnalysisControls details').open = false;
                }
                
                fetch('/analyze', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        filepath: filepath,
                        regions: analyzedRegions
                    })
                })
                .then(r => r.json())
                .then(d => {
                    const resultsDiv = document.getElementById('results');
                    if (filepath !== analyzedFile || regionRevision !== analyzedRevision) return;
                    if (d.error) {
                        resultsDiv.textContent = '分析錯誤: ' + d.error;
                        return;
                    }
                    const thresholds = simulationThresholds || (currentAnalysis && currentAnalysis.thresholds) || {brazing_rate_min: 85, defect_width_max: 20,
                        defect_size_min: 0.4, edge_distance_min: 1};
                    currentAnalysis = {original: d, edited: {...d}, regions: analyzedRegions, thresholds};
                    analysisDirty = true;
                    renderAnalysis('分析完成，請確認或編輯後按「存檔」');
                })
                .catch(e => {
                    if (filepath === analyzedFile && regionRevision === analyzedRevision)
                        document.getElementById('results').textContent = '分析失敗: ' + e.message;
                });
            }

            function ruleLabels(thresholds) {
                if (!thresholds) return ['Rule 1: Brazing rate', 'Rule 2: Defect width',
                    'Rule 3: Defect diameter and distance to outer boundary'];
                return [
                    `Rule 1: Brazing rate>${thresholds.brazing_rate_min}%`,
                    `Rule 2: Defect width≤${thresholds.defect_width_max}% of brazing width`,
                    `Rule 3: For defect>${thresholds.defect_size_min}mm in diameter, distance≥${thresholds.edge_distance_min}mm to outer boundary`
                ];
            }

            function renderAnalysis(message, editing = false) {
                if (simulationFile && !editing) {
                    renderSimulationSummary(message);
                    return;
                }
                if (simulationFile) document.getElementById('editAnalysisBtn').disabled = true;
                const results = document.getElementById('results');
                results.innerHTML = `
                    <p id="analysisMessage"></p>
                    <div class="result-item">
                        <div class="result-label" id="editRule1"></div>
                        <label>焊接率 (%) <input id="resultPercentage" type="number" min="0" max="100" step="any"></label>
                        <label>判定 <select id="resultCondition1"><option value="true">PASS</option><option value="false">FAIL</option></select></label>
                    </div>
                    <div class="result-item">
                        <div class="result-label" id="editRule2"></div>
                        <label>數值與說明 <textarea id="resultDetails2" maxlength="2000"></textarea></label>
                        <label>判定 <select id="resultCondition2"><option value="true">PASS</option><option value="false">FAIL</option></select></label>
                    </div>
                    <div class="result-item">
                        <div class="result-label">模擬判定門檻</div>
                        <p id="thresholdHelp"></p>
                        <label>焊接率下限 (%) <input id="thresholdRate" type="number" min="0" max="100" step="any"></label>
                        <label>缺陷寬度上限 (%) <input id="thresholdWidth" type="number" min="0" max="100" step="any"></label>
                        <label>缺陷尺寸門檻 (mm) <input id="thresholdSize" type="number" min="0" step="any"></label>
                        <label>距邊下限 (mm) <input id="thresholdDistance" type="number" min="0" step="any"></label>
                    </div>
                    <div class="result-item">
                        <div class="result-label" id="editRule3"></div>
                        <label>數值與說明 <textarea id="resultDetails3" maxlength="2000"></textarea></label>
                        <label>判定 <select id="resultCondition3"><option value="true">PASS</option><option value="false">FAIL</option></select></label>
                    </div>
                    <button id="saveAnalysisBtn" onclick="saveAnalysis()">存檔分析結果</button>
                    <p><strong>人工編輯資料不代表自動判定結果，不會重新計算；原始分析結果一併保留。</strong></p>
                    <details><summary>查看原始分析結果</summary><pre id="originalAnalysis"></pre></details>`;
                document.getElementById('analysisMessage').textContent = message;
                const edited = currentAnalysis.edited;
                const labels = ruleLabels(simulationFile ? simulationThresholds :
                    {brazing_rate_min: 85, defect_width_max: 20, defect_size_min: 0.4, edge_distance_min: 1});
                labels.forEach((label, index) => {
                    document.getElementById('editRule' + (index + 1)).textContent = label;
                });
                document.getElementById('thresholdHelp').textContent = simulationFile ?
                    '此門檻為產生模擬圖時的參考圖面快照，不可修改。' :
                    '存檔並建立參考圖面後，供模擬圖分析使用。舊資料需重新存檔。';
                const thresholds = currentAnalysis.thresholds || {brazing_rate_min: 85, defect_width_max: 20,
                    defect_size_min: 0.4, edge_distance_min: 1};
                for (const [id, key] of Object.entries({thresholdRate: 'brazing_rate_min',
                    thresholdWidth: 'defect_width_max', thresholdSize: 'defect_size_min',
                    thresholdDistance: 'edge_distance_min'})) {
                    document.getElementById(id).value = thresholds[key];
                    if (simulationFile) document.getElementById(id).disabled = true;
                }
                document.getElementById('resultPercentage').value = edited.normal_percentage;
                document.getElementById('resultDetails2').value = edited.condition_2_details;
                document.getElementById('resultDetails3').value = edited.condition_3_details;
                for (let i = 1; i <= 3; i++) {
                    document.getElementById('resultCondition' + i).value = String(edited['condition_' + i]);
                }
                document.getElementById('originalAnalysis').textContent = JSON.stringify(currentAnalysis.original, null, 2);
                results.querySelectorAll('input,textarea,select').forEach(element => {
                    element.addEventListener('input', () => {
                        analysisDirty = true;
                        document.getElementById('analysisMessage').textContent = '已修改，尚未存檔';
                    });
                    element.addEventListener('change', () => { analysisDirty = true; });
                });
            }

            function renderSimulationSummary(message) {
                const results = document.getElementById('results');
                results.innerHTML = `
                    <div class="result-item" id="summaryRule1"><div class="result-label"></div><div class="result-value"></div></div>
                    <div class="result-item" id="summaryRule2"><div class="result-label"></div><div class="result-value"></div></div>
                    <div class="result-item" id="summaryRule3"><div class="result-label"></div><div class="result-value"></div></div>`;
                const edited = currentAnalysis.edited;
                const original = currentAnalysis.original;
                const thresholds = simulationThresholds || currentAnalysis.thresholds;
                const labels = ruleLabels(thresholds);
                labels[0] = 'Rule 1: Brazing rate>85%';
                for (let i = 1; i <= 3; i++) {
                    const item = document.getElementById('summaryRule' + i);
                    item.classList.add('pass');
                    item.querySelector('.result-label').textContent = labels[i - 1];
                    item.querySelector('.result-value').textContent = i === 1 ?
                        (simulatedRate === null ? '舊版圖面未提供隨機值' : `${simulatedRate.toFixed(2)}% ✓ PASS`) : '✓ PASS';
                }
                const formatResults = values => [
                    `${values.normal_percentage}% ${values.condition_1 ? 'PASS' : 'FAIL'}`,
                    `${values.condition_2 ? 'PASS' : 'FAIL'} ${values.condition_2_details}`,
                    `${values.condition_3 ? 'PASS' : 'FAIL'} ${values.condition_3_details}`
                ].map((value, i) => ruleLabels(thresholds)[i] + '\\n' + value.trim()).join('\\n\\n');
                document.getElementById('actualAnalysis').textContent =
                    '實際分析結果：\\n' + formatResults(original) +
                    '\\n\\n人工修改資料（編輯中尚未存檔的內容不會顯示）：\\n' + formatResults(edited);
                const editButton = document.getElementById('editAnalysisBtn');
                editButton.disabled = false;
                editButton.onclick = () => renderAnalysis('編輯分析結果', true);
                document.getElementById('simulationAnalysisControls').hidden = false;
            }

            function loadSavedAnalysis(message) {
                currentAnalysis = null;
                analysisDirty = false;
                const loadedFile = filepath;
                const loadedRevision = regionRevision;
                if (regions.length === 0) {
                    document.getElementById('results').textContent = '框選框已刪除，請重新建立後再分析';
                    return;
                }
                fetch('/analysis-data?filepath=' + encodeURIComponent(loadedFile))
                    .then(r => r.json().then(d => {
                        if (!r.ok) throw new Error(d.error || '讀取分析資料失敗');
                        return d;
                    }))
                    .then(d => {
                        if (filepath !== loadedFile || regionRevision !== loadedRevision) return;
                        if (d.analysis) {
                            currentAnalysis = d.analysis;
                            setupCanvas(d.analysis.regions);
                            renderAnalysis('已載入此圖先前存檔的分析資料及選取區域');
                        } else if (simulationFile && simulationThresholds) {
                            analyzeImage();
                        } else document.getElementById('results').textContent = message;
                    })
                    .catch(e => {
                        if (filepath === loadedFile && regionRevision === loadedRevision) document.getElementById('results').textContent = '讀取分析資料失敗: ' + e.message;
                    });
            }

            function saveAnalysis() {
                const percentageInput = document.getElementById('resultPercentage');
                if (!percentageInput.value || !percentageInput.checkValidity()) {
                    alert('請輸入 0 到 100 之間的焊接率');
                    return;
                }
                if (canonicalJson(normalizeRegions(currentAnalysis.regions)) !== canonicalJson(normalizeRegions(getImageRegions()))) {
                    alert('選取區域已變更，請先重新分析再存檔');
                    return;
                }

                function canonicalJson(value) {
                    if (Array.isArray(value)) return '[' + value.map(canonicalJson).join(',') + ']';
                    if (value && typeof value === 'object')
                        return '{' + Object.keys(value).sort().map(key => JSON.stringify(key) + ':' + canonicalJson(value[key])).join(',') + '}';
                    return JSON.stringify(value);
                }
                function normalizeRegions(value) {
                    if (Array.isArray(value)) return value.map(toPolygon);
                    return {mode: value.mode, weld: value.weld.map(toPolygon), sample: toPolygon(value.sample)};
                }
                const edited = {
                    normal_percentage: Number(percentageInput.value),
                    condition_1: document.getElementById('resultCondition1').value === 'true',
                    condition_2: document.getElementById('resultCondition2').value === 'true',
                    condition_3: document.getElementById('resultCondition3').value === 'true',
                    condition_2_details: document.getElementById('resultDetails2').value,
                    condition_3_details: document.getElementById('resultDetails3').value
                };
                const thresholds = {};
                for (const [id, key] of Object.entries({thresholdRate: 'brazing_rate_min',
                    thresholdWidth: 'defect_width_max', thresholdSize: 'defect_size_min',
                    thresholdDistance: 'edge_distance_min'})) {
                    const input = document.getElementById(id);
                    if (!input.value || !input.checkValidity()) { alert('請輸入有效的模擬判定門檻'); return; }
                    thresholds[key] = Number(input.value);
                }
                const record = {...currentAnalysis, regions: getImageRegions(), edited, thresholds};
                const savedFile = filepath;
                const fields = document.querySelectorAll('#results input, #results textarea, #results select, #saveAnalysisBtn');
                document.getElementById('deleteRegionsBtn').disabled = true;
                const disabledStates = Array.from(fields, element => element.disabled);
                fields.forEach(element => { element.disabled = true; });
                fetch('/analysis-data', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({filepath: savedFile, analysis: record})
                })
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '存檔失敗');
                    return d;
                }))
                .then(d => {
                    if (filepath !== savedFile) return;
                    currentAnalysis = d.analysis;
                    analysisDirty = false;
                    updateRegionButtons();
                    renderAnalysis('分析資料已存檔；人工判定不會自動重新計算');
                })
                .catch(e => {
                    fields.forEach((element, index) => { element.disabled = disabledStates[index]; });
                    updateRegionButtons();
                    alert(e.message);
                });
            }
        </script>
    </body>
    </html>
    '''
    return html

def uploaded_path(filename):
    safe_filename = secure_filename(filename)
    path = os.path.realpath(os.path.join(app.config['UPLOAD_FOLDER'], safe_filename))
    upload_folder = os.path.realpath(app.config['UPLOAD_FOLDER'])
    if os.path.commonpath([upload_folder, path]) != upload_folder or not os.path.isfile(path):
        return None
    return path

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/preview/<filename>')
def preview_file(filename):
    filepath = uploaded_path(filename)
    if not filepath:
        return jsonify({"error": "文件不存在"}), 404
    try:
        with Image.open(filepath) as image:
            preview = image.convert('RGB')
            output = io.BytesIO()
            preview.save(output, format='PNG')
            output.seek(0)
        return send_file(output, mimetype='image/png')
    except Exception as e:
        return jsonify({"error": f"無法讀取圖片: {e}"}), 400

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file or not allowed_file(file.filename):
        return jsonify({"error": "不支持的文件"}), 400
    
    name = secure_filename(file.filename)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=app.config['UPLOAD_FOLDER'], delete=False) as temporary:
            temporary_path = temporary.name
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.stream.read(1024 * 1024), b''):
                digest.update(chunk)
                temporary.write(chunk)
        stem, extension = os.path.splitext(name)
        filename = f'{digest.hexdigest()}-{stem[:120]}{extension}'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.replace(temporary_path, filepath)
        temporary_path = None
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    
    return jsonify({"filepath": filepath, "url": f"/uploads/{filename}", "preview_url": f"/preview/{filename}"})

def analysis_source(filepath):
    if not isinstance(filepath, str) or not filepath:
        raise ValueError("請先上傳有效圖片")
    source = uploaded_path(os.path.basename(filepath))
    if not source or os.path.realpath(source) != os.path.realpath(filepath):
        raise ValueError("請先上傳有效圖片")
    return source

def read_analysis(source):
    path = source + '.analysis.json'
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as file:
        return json.load(file)

def validate_thresholds(values):
    if not isinstance(values, dict):
        raise ValueError("參考圖面尚未保存判定門檻，請重新分析、存檔並建立參考圖面")
    result = {}
    for key in DEFAULT_THRESHOLDS:
        value = values.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (key in ('brazing_rate_min', 'defect_width_max') and value > 100)):
            raise ValueError("判定門檻無效")
        result[key] = value
    return result

def validate_sample_id(value):
    if not isinstance(value, str) or len(value) > 100 or any(ord(char) < 32 for char in value):
        raise ValueError("Sample ID 格式無效")
    return value.strip()

def validate_analysis(data, size):
    if not isinstance(data, dict):
        raise ValueError("分析資料格式無效")
    results = {}
    for field in ('original', 'edited'):
        values = data.get(field)
        if not isinstance(values, dict):
            raise ValueError("缺少分析結果")
        percentage = values.get('normal_percentage')
        if (isinstance(percentage, bool) or not isinstance(percentage, (int, float))
                or not math.isfinite(percentage) or not 0 <= percentage <= 100):
            raise ValueError("焊接率須介於 0 至 100")
        cleaned = {'normal_percentage': percentage}
        for key in ('condition_1', 'condition_2', 'condition_3'):
            if not isinstance(values.get(key), bool):
                raise ValueError("判定須為 PASS 或 FAIL")
            cleaned[key] = values[key]
        for key in ('condition_2_details', 'condition_3_details'):
            if not isinstance(values.get(key), str) or len(values[key]) > 2000:
                raise ValueError("數值與說明格式無效")
            cleaned[key] = values[key]
        results[field] = cleaned
    results['regions'] = validate_regions(data.get('regions'), *size)
    if 'thresholds' in data:
        results['thresholds'] = validate_thresholds(data['thresholds'])
    return results

@app.route('/analysis-data', methods=['GET', 'POST'])
def analysis_data():
    data = (request.get_json(silent=True) or {}) if request.method == 'POST' else {}
    filepath = data.get('filepath') if request.method == 'POST' else request.args.get('filepath')
    try:
        source = analysis_source(filepath)
        if request.method == 'GET':
            return jsonify({'analysis': read_analysis(source)})
        with Image.open(source) as image:
            analysis = validate_analysis(data.get('analysis'), image.size)
            if os.path.basename(source).startswith('simulated-'):
                actual_thresholds = validate_thresholds(json.loads(image.info['thresholds']) if 'thresholds' in image.info else None)
                if analysis.get('thresholds') != actual_thresholds:
                    raise ValueError('模擬圖面的判定門檻不可修改')
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=app.config['UPLOAD_FOLDER'],
                                             delete=False) as temporary:
                temp_path = temporary.name
                json.dump(analysis, temporary, ensure_ascii=False, allow_nan=False)
            os.replace(temp_path, source + '.analysis.json')
            temp_path = None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
        return jsonify({'analysis': analysis})
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({'error': f'分析資料處理失敗: {e}'}), 400

def reference_path(layer, reference_id=None):
    if layer not in ('SP', 'T1'):
        return None
    if reference_id is None or reference_id == 'legacy':
        filename = f'{layer}.png'
    elif (isinstance(reference_id, str) and len(reference_id) == 32
          and all(char in '0123456789abcdef' for char in reference_id)):
        filename = f'{layer}-{reference_id}.png'
    else:
        return None
    return os.path.join(app.config['REFERENCE_FOLDER'], filename)

def read_reference(path, layer, reference_id):
    with Image.open(path) as image:
        regions = validate_regions(json.loads(image.info['regions']), *image.size)
        analysis = (validate_analysis(json.loads(image.info['analysis']), image.size)
                    if 'analysis' in image.info else None)
        return {
            'id': reference_id, 'layer': layer,
            'name': image.info.get('reference_name', f'{layer} 舊版參考圖面'),
            'created_at': image.info.get('created_at', ''),
            'sample_id': validate_sample_id(image.info.get('sample_id', '')),
            'regions': regions, 'analysis': analysis
        }

def validate_regions(regions, width, height):
    if isinstance(regions, dict):
        mode = regions.get('mode')
        weld = regions.get('weld')
        if mode not in ('single', 'separate', 'ring') or not isinstance(weld, list):
            raise ValueError("焊接面設定無效")
        if len(weld) != (1 if mode == 'single' else 2):
            raise ValueError("焊接面封閉線數量不正確")
        polygons = [validate_regions([part, part], width, height)[0]
                    for part in weld]
        sample = validate_regions([regions.get('sample')] * 2, width, height)[0]
        for polygon in polygons:
            if not polygon_inside(polygon, sample):
                raise ValueError("焊接面封閉線必須完全位於樣品面內且不可接觸邊界")
        if mode == 'ring' and not polygon_inside(polygons[1], polygons[0]):
            raise ValueError("環狀焊接面的內線必須完全位於外線內且不可接觸邊界")
        if mode == 'separate' and polygons_overlap(polygons[0], polygons[1]):
            raise ValueError("兩個焊接面不可重疊或接觸")
        result = {'mode': mode, 'weld': polygons, 'sample': sample}
        if not geometry_mask(result, width, height).any():
            raise ValueError("焊接面不包含像素")
        return result
    if not isinstance(regions, list) or len(regions) != 2:
        raise ValueError("請設定兩個焊接區域")
    result = []
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("焊接區域格式無效")
        if 'points' not in region:
            x, y, w, h = (float(region[key]) for key in ('x', 'y', 'w', 'h'))
            if not all(math.isfinite(value) for value in (x, y, w, h)):
                raise ValueError("焊接區域座標無效")
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
            if w <= 0 or h <= 0 or x2 <= x1 or y2 <= y1:
                raise ValueError("焊接區域不在圖面內")
            result.append({'x': x1, 'y': y1, 'w': x2 - x1, 'h': y2 - y1})
            continue
        points = region['points']
        if not isinstance(points, list) or not 3 <= len(points) <= 100:
            raise ValueError("每個焊接區域須有 3 至 100 個端點")
        clean = []
        for point in points:
            x, y = float(point['x']), float(point['y'])
            if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= width or not 0 <= y <= height:
                raise ValueError("焊接區域端點不在圖面內")
            clean.append({'x': x, 'y': y})
        area = sum(a['x'] * b['y'] - b['x'] * a['y']
                   for a, b in zip(clean, clean[1:] + clean[:1]))
        if abs(area) < 1:
            raise ValueError("焊接區域面積太小")
        for i, a in enumerate(clean):
            b = clean[(i + 1) % len(clean)]
            if a == b:
                raise ValueError("焊接區域不能有重複的相鄰端點")
            for j in range(i + 1, len(clean)):
                if j == i + 1 or (i == 0 and j == len(clean) - 1):
                    continue
                c, d = clean[j], clean[(j + 1) % len(clean)]
                if segments_intersect(a, b, c, d):
                    raise ValueError("焊接區域邊線不可交叉")
        validated = {'points': clean}
        if not region_mask(validated)[1].any():
            raise ValueError("焊接區域不包含像素")
        result.append(validated)
    return result

def segments_intersect(a, b, c, d):
    def orientation(p, q, r):
        return (q['x'] - p['x']) * (r['y'] - p['y']) - (q['y'] - p['y']) * (r['x'] - p['x'])

    def on_segment(p, q, r):
        return (min(p['x'], r['x']) <= q['x'] <= max(p['x'], r['x']) and
                min(p['y'], r['y']) <= q['y'] <= max(p['y'], r['y']))

    o1, o2, o3, o4 = orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)
    if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and ((o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)):
        return True
    return ((o1 == 0 and on_segment(a, c, b)) or (o2 == 0 and on_segment(a, d, b)) or
            (o3 == 0 and on_segment(c, a, d)) or (o4 == 0 and on_segment(c, b, d)))

def region_points(region):
    if 'points' in region:
        return region['points']
    x, y, w, h = (region[k] for k in ('x', 'y', 'w', 'h'))
    return [{'x': x, 'y': y}, {'x': x + w, 'y': y},
            {'x': x + w, 'y': y + h}, {'x': x, 'y': y + h}]

def region_mask(region):
    points = region_points(region)
    x1, y1 = math.floor(min(p['x'] for p in points)), math.floor(min(p['y'] for p in points))
    x2, y2 = math.ceil(max(p['x'] for p in points)), math.ceil(max(p['y'] for p in points))
    xs = np.arange(x1, x2)[None, :] + 0.5
    ys = np.arange(y1, y2)[:, None] + 0.5
    mask = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for a, b in zip(points, points[1:] + points[:1]):
        if a['y'] != b['y']:
            mask ^= ((a['y'] > ys) != (b['y'] > ys)) & (
                xs < (b['x'] - a['x']) * (ys - a['y']) / (b['y'] - a['y']) + a['x'])
    return (x1, y1, x2, y2), mask

def point_inside_polygon(point, polygon):
    inside = False
    points = region_points(polygon)
    for a, b in zip(points, points[1:] + points[:1]):
        if ((a['y'] > point['y']) != (b['y'] > point['y']) and
                point['x'] < (b['x'] - a['x']) * (point['y'] - a['y']) /
                (b['y'] - a['y']) + a['x']):
            inside = not inside
    return inside

def boundaries_intersect(first, second):
    a = region_points(first)
    b = region_points(second)
    return any(segments_intersect(p, q, r, s)
               for p, q in zip(a, a[1:] + a[:1])
               for r, s in zip(b, b[1:] + b[:1]))

def polygon_inside(inner, outer):
    return not boundaries_intersect(inner, outer) and point_inside_polygon(region_points(inner)[0], outer)

def polygons_overlap(first, second):
    return (boundaries_intersect(first, second) or
            point_inside_polygon(region_points(first)[0], second) or
            point_inside_polygon(region_points(second)[0], first))

def geometry_mask(geometry, width, height):
    mask = np.zeros((height, width), dtype=bool)
    parts = geometry['weld'] if isinstance(geometry, dict) else geometry
    for index, region in enumerate(parts):
        (x1, y1, x2, y2), selected = region_mask(region)
        if isinstance(geometry, dict) and geometry['mode'] == 'ring' and index == 1:
            mask[y1:y2, x1:x2] &= ~selected
        else:
            mask[y1:y2, x1:x2] |= selected
    return mask

def polygon_mask(region, width, height):
    mask = np.zeros((height, width), dtype=bool)
    (x1, y1, x2, y2), selected = region_mask(region)
    mask[y1:y2, x1:x2] = selected
    return mask

def regions_equal(first, second):
    if isinstance(first, dict) != isinstance(second, dict):
        return False
    if isinstance(first, dict):
        return (first['mode'] == second['mode'] and
                [region_points(p) for p in first['weld']] == [region_points(p) for p in second['weld']] and
                region_points(first['sample']) == region_points(second['sample']))
    return [region_points(p) for p in first] == [region_points(p) for p in second]

def distance_to_boundary(region, xs, ys):
    points = region_points(region)
    min_distance = np.full(xs.shape, np.inf)
    for a, b in zip(points, points[1:] + points[:1]):
        dx, dy = b['x'] - a['x'], b['y'] - a['y']
        length = dx * dx + dy * dy
        if not length:
            continue
        t = np.clip(((xs - a['x']) * dx + (ys - a['y']) * dy) / length, 0, 1)
        min_distance = np.minimum(min_distance, np.hypot(xs - a['x'] - t * dx, ys - a['y'] - t * dy))
    return max(0.0, float(min_distance.min()) - 0.5)

@app.route('/reference/<layer>')
def reference_status(layer):
    reference_id = request.args.get('id')
    path = reference_path(layer, reference_id)
    if not path:
        return jsonify({"error": "層別或參考紀錄 ID 無效"}), 400
    try:
        if reference_id is not None:
            if not os.path.isfile(path):
                return jsonify({"error": "參考紀錄不存在"}), 404
            return jsonify(dict(read_reference(path, layer, reference_id), exists=True))
        records = []
        for filename in sorted(os.listdir(app.config['REFERENCE_FOLDER'])):
            if filename == f'{layer}.png':
                record_id = 'legacy'
            elif filename.startswith(f'{layer}-') and filename.endswith('.png'):
                record_id = filename[len(layer) + 1:-4]
            else:
                continue
            record_path = reference_path(layer, record_id)
            if record_path:
                records.append(read_reference(record_path, layer, record_id))
        records.sort(key=lambda record: record['created_at'], reverse=True)
        legacy = next((record for record in records if record['id'] == 'legacy'), None)
        return jsonify({"exists": bool(records), "records": records,
                        "analysis": legacy['analysis'] if legacy else None})
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"參考資料讀取失敗: {e}"}), 400

@app.route('/reference/<layer>/load', methods=['POST'])
def load_reference(layer):
    data = request.get_json(silent=True) or {}
    reference_id = data.get('reference_id')
    path = reference_path(layer, reference_id)
    if reference_id is None or not path:
        return jsonify({"error": "層別或參考紀錄 ID 無效"}), 400
    if not os.path.isfile(path):
        return jsonify({"error": "參考紀錄不存在"}), 404
    created_paths = []
    try:
        record = read_reference(path, layer, reference_id)
        filename = f'loaded-reference-{uuid.uuid4().hex}.png'
        destination = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        with open(path, 'rb') as source, open(destination, 'xb') as target:
            created_paths.append(destination)
            target.write(source.read())
        if record['analysis']:
            with open(destination + '.analysis.json', 'x', encoding='utf-8') as target:
                created_paths.append(destination + '.analysis.json')
                json.dump(record['analysis'], target, ensure_ascii=False, allow_nan=False)
        return jsonify(dict(record, filepath=destination, preview_url=f'/preview/{filename}'))
    except (OSError, KeyError, TypeError, ValueError) as e:
        for created_path in created_paths:
            if os.path.isfile(created_path):
                os.unlink(created_path)
        return jsonify({"error": f"參考紀錄載入失敗: {e}"}), 400

def build_reference_png(source, regions, sample_id, name=None, created_at=None, thresholds=None):
    with Image.open(source) as image:
        regions = validate_regions(regions, *image.size)
        saved_analysis = read_analysis(source)
        if saved_analysis:
            saved_analysis = validate_analysis(saved_analysis, image.size)
            if not regions_equal(saved_analysis['regions'], regions):
                raise ValueError("選取區域與已存分析資料不同，請重新分析並存檔")
        if saved_analysis and 'thresholds' in saved_analysis:
            stored_thresholds = saved_analysis['thresholds']
        else:
            stored_thresholds = validate_thresholds(thresholds) if thresholds is not None else DEFAULT_THRESHOLDS.copy()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('regions', json.dumps(regions))
        metadata.add_text('sample_id', sample_id)
        metadata.add_text('thresholds', json.dumps(stored_thresholds))
        if name is not None:
            metadata.add_text('reference_name', name)
            metadata.add_text('created_at', created_at or datetime.now(timezone.utc).isoformat())
        if saved_analysis:
            metadata.add_text('analysis', json.dumps(saved_analysis, ensure_ascii=False))
        buffer = io.BytesIO()
        image.convert('RGB').save(buffer, format='PNG', pnginfo=metadata)
        return buffer.getvalue()

def write_reference_file(source, destination, regions, sample_id, name=None, created_at=None, thresholds=None):
    data = build_reference_png(source, regions, sample_id, name, created_at, thresholds)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=app.config['REFERENCE_FOLDER'], delete=False) as temporary:
            temporary_path = temporary.name
            temporary.write(data)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)

@app.route('/reference/export', methods=['POST'])
def export_reference():
    data = request.get_json(silent=True) or {}
    try:
        name = data.get('name')
        if name is not None:
            if (not isinstance(name, str) or not name.strip() or len(name) > 100
                    or any(ord(char) < 32 for char in name)):
                raise ValueError('圖面名稱須為 1 至 100 字，不可包含控制字元')
            name = name.strip()
        sample_id = validate_sample_id(data.get('sample_id', ''))
        png = build_reference_png(analysis_source(data.get('filepath', '')), data.get('regions'),
                                  sample_id, name, thresholds=data.get('thresholds'))
        return send_file(io.BytesIO(png), mimetype='image/png', as_attachment=True,
                         download_name='reference.png')
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"匯出參考檔失敗: {e}"}), 400

@app.route('/reference', methods=['POST'])
def create_reference():
    data = request.get_json(silent=True) or {}
    filepath = data.get('filepath', '')
    layer = data.get('layer')
    destination = reference_path(layer)
    if not destination:
        return jsonify({"error": "不支持的層別"}), 400
    try:
        reference_id = None
        name = data.get('name')
        if 'name' in data:
            if (not isinstance(name, str) or not name.strip() or len(name) > 100
                    or any(ord(char) < 32 for char in name)):
                raise ValueError('圖面名稱須為 1 至 100 字，不可包含控制字元')
            name = name.strip()
            reference_id = uuid.uuid4().hex
            destination = reference_path(layer, reference_id)
        sample_id = validate_sample_id(data.get('sample_id', ''))
        write_reference_file(analysis_source(filepath), destination, data.get('regions'), sample_id, name,
                             thresholds=data.get('thresholds'))
        return jsonify({"message": "參考圖面已建立", "layer": layer,
                        "id": reference_id or 'legacy', "name": name})
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"建立參考圖面失敗: {e}"}), 400

@app.route('/reference/<layer>/overwrite', methods=['POST'])
def overwrite_reference(layer):
    data = request.get_json(silent=True) or {}
    reference_id = data.get('reference_id')
    path = reference_path(layer, reference_id)
    if reference_id is None or not path:
        return jsonify({"error": "層別或參考紀錄 ID 無效"}), 400
    if not os.path.isfile(path):
        return jsonify({"error": "參考紀錄不存在"}), 404
    try:
        sample_id = validate_sample_id(data.get('sample_id', ''))
        with Image.open(path) as existing:
            name = existing.info.get('reference_name')
            created_at = existing.info.get('created_at')
        write_reference_file(analysis_source(data.get('filepath', '')), path, data.get('regions'),
                             sample_id, name, created_at, thresholds=data.get('thresholds'))
        return jsonify({"message": "參考紀錄已覆蓋", "layer": layer, "id": reference_id, "name": name})
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"覆蓋參考紀錄失敗: {e}"}), 400

@app.route('/reference/<layer>/import', methods=['POST'])
def import_reference(layer):
    if not reference_path(layer):
        return jsonify({"error": "不支持的層別"}), 400
    file = request.files.get('file')
    if not file:
        return jsonify({"error": "請選擇參考圖面檔案"}), 400
    temporary_path = None
    created_paths = []
    try:
        data = file.read()
        with Image.open(io.BytesIO(data)) as image:
            if image.format != 'PNG':
                raise ValueError('請選擇本程式儲存的參考圖面 PNG')
            regions = validate_regions(json.loads(image.info['regions']), *image.size)
            sample_id = validate_sample_id(image.info.get('sample_id', ''))
            analysis = (validate_analysis(json.loads(image.info['analysis']), image.size)
                        if 'analysis' in image.info else None)
            if analysis and not regions_equal(analysis['regions'], regions):
                raise ValueError('參考圖面的框選位置與分析資料不一致')
            name = image.info.get('reference_name', '')
            created_at = image.info.get('created_at', '')
        filename = f'imported-reference-{uuid.uuid4().hex}.png'
        destination = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        with tempfile.NamedTemporaryFile(dir=app.config['UPLOAD_FOLDER'], delete=False) as temporary:
            temporary_path = temporary.name
            temporary.write(data)
        os.replace(temporary_path, destination)
        temporary_path = None
        created_paths.append(destination)
        if analysis:
            with open(destination + '.analysis.json', 'x', encoding='utf-8') as target:
                created_paths.append(destination + '.analysis.json')
                json.dump(analysis, target, ensure_ascii=False, allow_nan=False)
        return jsonify({"filepath": destination, "preview_url": f'/preview/{filename}',
                        "regions": regions, "analysis": analysis, "sample_id": sample_id,
                        "name": name, "created_at": created_at})
    except (OSError, KeyError, TypeError, ValueError) as e:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        for created_path in created_paths:
            if os.path.isfile(created_path):
                os.unlink(created_path)
        return jsonify({"error": f"讀取參考圖面失敗: {e}"}), 400

def rgb_similarity(original, generated):
    difference = np.abs(original.astype(np.int16) - generated.astype(np.int16)).mean()
    return float(100 * (1 - difference / 255))

def blue_pixel_mask(pixels):
    rgb = pixels.astype(np.int16)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (blue > 100) & (blue > red + 40) & (blue > green + 40)

def warm_pixel_mask(pixels):
    rgb = pixels.astype(np.int16)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    chroma = red - np.minimum(green, blue)
    return ((red >= 70) & (red > green) & (red > blue) & (chroma >= 50) &
            ((green >= blue) | (4 * (blue - green) <= chroma)))

def adjust_weld_warm_area(original, generated, selected, rng):
    reference_warm = selected & warm_pixel_mask(original)
    current_warm = selected & warm_pixel_mask(generated)
    movable = selected & ~near_contour(original)
    target = (int(reference_warm.sum()) * 9 + 5) // 10
    current_count = int(current_warm.sum())
    output = generated.copy()
    if current_count > target:
        excess = current_count - target
        newly_warm = np.flatnonzero((current_warm & ~reference_warm & movable).reshape(-1))
        changed = rng.choice(newly_warm, min(excess, len(newly_warm)), replace=False)
        output.reshape(-1, 3)[changed] = original.reshape(-1, 3)[changed]
        excess -= len(changed)
        if excess:
            remaining = np.flatnonzero((current_warm & reference_warm & movable).reshape(-1))
            changed = rng.choice(remaining, min(excess, len(remaining)), replace=False)
            pool_mask = movable & ~warm_pixel_mask(original) & ~(original.max(axis=2) < 30)
            if not pool_mask.any():
                pool_mask = movable & ~warm_pixel_mask(original)
            if not pool_mask.any():
                pool_mask = ~warm_pixel_mask(original)
            if not pool_mask.any():
                raise ValueError('圖面沒有可用的非紅橘色，無法縮小紅橘面積')
            pool = np.flatnonzero(pool_mask.reshape(-1))
            pixels = output.reshape(-1, 3)
            pixels[changed] = original.reshape(-1, 3)[rng.choice(pool, len(changed), replace=len(pool) < len(changed))]
    elif current_count < target:
        candidates = np.flatnonzero((reference_warm & ~current_warm & movable).reshape(-1))
        changed = rng.choice(candidates, min(target - current_count, len(candidates)), replace=False)
        output.reshape(-1, 3)[changed] = original.reshape(-1, 3)[changed]
    return output

def near_contour(pixels, threshold=48, radius=2):
    luma = pixels.astype(np.int16).mean(axis=2)
    edge = np.zeros(luma.shape, dtype=bool)
    edge[:, 1:] |= np.abs(luma[:, 1:] - luma[:, :-1]) >= threshold
    edge[:, :-1] |= np.abs(luma[:, 1:] - luma[:, :-1]) >= threshold
    edge[1:, :] |= np.abs(luma[1:, :] - luma[:-1, :]) >= threshold
    edge[:-1, :] |= np.abs(luma[1:, :] - luma[:-1, :]) >= threshold
    for _ in range(radius):
        grown = edge.copy()
        grown[1:, :] |= edge[:-1, :]
        grown[:-1, :] |= edge[1:, :]
        grown[:, 1:] |= edge[:, :-1]
        grown[:, :-1] |= edge[:, 1:]
        edge = grown
    return edge

def generate_region(original, mask, is_weld, rng=None, target_difference=None, candidates=None, band=None):
    if not mask.any():
        return original.copy(), None
    rng = rng if rng is not None else np.random.default_rng()
    lower, upper = band or ((93, 99) if is_weld else (95, 99))
    if target_difference is None:
        target_difference = rng.uniform(0.01, 0.05)
    frozen_map = near_contour(original)
    for attempt in range(12):
        attempt_candidates = candidates or (1, 1, 2, 2, 4, 4, 8, 8, 16, 16, 16, 16)[attempt]
        generated, similarity = _relocate_region(original, mask, rng, target_difference, attempt_candidates, frozen_map, dark_guard=is_weld)
        if generated is not None and lower <= similarity <= upper:
            return generated, similarity
    raise ValueError(f'無法在不產生新顏色的前提下，產生符合 {lower}～{upper}% RGB 近似度的區域')

def _relocate_region(original, mask, rng, target_difference, candidates=1, frozen_map=None, dark_guard=False):
    height, width = original.shape[:2]
    grid_height, grid_width = max(2, min(16, height // 32)), max(2, min(16, width // 32))
    ys, xs = np.nonzero(mask)
    count_total = len(ys)
    if frozen_map is None:
        frozen_map = near_contour(original)
    eligible_map = mask & ~frozen_map
    frozen = frozen_map[ys, xs]
    flat = original.reshape(-1, 3).astype(np.int16)
    source = flat[ys * width + xs]
    dark_flat = (original.max(axis=2) < 30).reshape(-1)
    source_dark = dark_flat[ys * width + xs]
    fields = []
    for _ in range(candidates):
        noise = rng.integers(0, 256, (grid_height, grid_width, 3), dtype=np.uint8)
        field = np.asarray(Image.fromarray(noise).resize((width, height), Image.BICUBIC))
        offsets = (field[ys, xs].astype(np.float32) - 127.5) / 127.5
        fields.append(offsets)
    order = np.argsort(-(fields[0][:, 2] * 127.5 + 127.5).astype(np.int16))

    def best_candidates(radius):
        best_difference = np.zeros(count_total, dtype=np.float32)
        best_sx, best_sy = xs.copy(), ys.copy()
        for offsets in fields:
            sx0 = np.clip(xs + np.rint(offsets[:, 0] * radius).astype(np.intp), 0, width - 1)
            sy0 = np.clip(ys + np.rint(offsets[:, 1] * radius).astype(np.intp), 0, height - 1)
            movable = eligible_map[sy0, sx0] & ~frozen
            if dark_guard:
                movable &= dark_flat[sy0 * width + sx0] == source_dark
            moved_flat = flat[sy0 * width + sx0]
            difference = np.where(
                movable, np.abs(moved_flat - source).sum(axis=1, dtype=np.float32) / (3 * 255), 0.0)
            better = difference > best_difference
            best_difference[better] = difference[better]
            best_sx[better], best_sy[better] = sx0[better], sy0[better]
        return best_difference, best_sx, best_sy

    sample_size = min(count_total, 150_000)
    sample = np.sort(rng.integers(0, count_total, sample_size))
    sub_order = np.argsort(-(fields[0][sample, 2] * 127.5 + 127.5).astype(np.int16))

    def sample_candidates(radius):
        best_difference = np.zeros(sample_size, dtype=np.float32)
        best_sx, best_sy = xs[sample].copy(), ys[sample].copy()
        for offsets in fields:
            off = offsets[sample]
            sx0 = np.clip(xs[sample] + np.rint(off[:, 0] * radius).astype(np.intp), 0, width - 1)
            sy0 = np.clip(ys[sample] + np.rint(off[:, 1] * radius).astype(np.intp), 0, height - 1)
            movable = eligible_map[sy0, sx0] & ~frozen[sample]
            if dark_guard:
                movable &= dark_flat[sy0 * width + sx0] == source_dark[sample]
            difference = np.where(
                movable, np.abs(flat[sy0 * width + sx0] - source[sample]).sum(axis=1, dtype=np.float32) / (3 * 255), 0.0)
            better = difference > best_difference
            best_difference[better] = difference[better]
            best_sx[better], best_sy[better] = sx0[better], sy0[better]
        return best_difference, best_sx, best_sy

    best, best_error = None, float('inf')
    for radius in (2, 8, 32, 128, 384):
        sample_difference = sample_candidates(radius)[0]
        cumulative = np.cumsum(sample_difference[sub_order]) / sample_size
        k = int(np.searchsorted(cumulative, target_difference))
        for count in {min(k, sample_size), min(k + 1, sample_size)}:
            difference = cumulative[count - 1] if count else 0.0
            if abs(difference - target_difference) < best_error:
                best_error, best = abs(difference - target_difference), (radius, count / sample_size)
    if best is None:
        return None, None
    radius, fraction = best
    pixel_difference, sx0, sy0 = best_candidates(radius)
    moved = np.zeros(count_total, dtype=bool)
    moved[order[:int(round(fraction * count_total))]] = True
    moved &= pixel_difference > 0
    sx = np.where(moved, sx0, xs)
    sy = np.where(moved, sy0, ys)
    generated = original.copy()
    generated[ys, xs] = original[sy, sx]
    return generated, rgb_similarity(original[mask], generated[mask])


def generate_weld(original, selected, rng=None, target_difference=None, candidates=None):
    return generate_region(original, selected, True, rng, target_difference, candidates)

def simulate_weld(original, selected, rng=None):
    if not selected.any():
        raise ValueError('焊接區域沒有像素')
    rng = rng if rng is not None else np.random.default_rng()
    target = rng.uniform(0.015, 0.025)
    best, best_gap = None, float('inf')
    fallback, fallback_gap = None, float('inf')
    frozen_map = near_contour(original)
    for attempt in range(20):
        candidates = (1, 1, 2, 2, 4, 4, 8, 8, 16, 16, 16, 16)[min(attempt, 11)]
        generated, _ = _relocate_region(original, selected, rng, target, candidates, frozen_map, dark_guard=attempt < 10)
        if generated is None:
            target = min(0.2, target + 0.002)
            continue
        generated = adjust_weld_warm_area(original, generated, selected, rng)
        similarity = rgb_similarity(original[selected], generated[selected])
        if 97 <= similarity <= 99 and abs(similarity - 98) < best_gap:
            best, best_gap = (generated, similarity), abs(similarity - 98)
        if 95 <= similarity <= 99 and abs(similarity - 98) < fallback_gap:
            fallback, fallback_gap = (generated, similarity), abs(similarity - 98)
        if best_gap <= 0.5:
            break
        target = min(0.2, max(0.005, target + (similarity - 98) / 200))
    if best is not None:
        return best
    if fallback is not None:
        return fallback
    raise ValueError('無法同時縮小焊接區紅橘面積及維持 95～99% RGB 近似度')

def generate_background(original, mask, band=None, target_difference=None):
    return generate_region(original, mask, False, None, target_difference, None, band)

@app.route('/simulate', methods=['POST'])
def simulate():
    data = request.get_json(silent=True) or {}
    layer = data.get('layer')
    if not reference_path(layer):
        return jsonify({"error": "層別或參考紀錄 ID 無效"}), 400
    if data.get('filepath'):
        try:
            reference = analysis_source(data['filepath'])
        except ValueError:
            return jsonify({"error": "參考檔無效，請重新打開參考檔"}), 400
    else:
        reference = reference_path(layer, data.get('reference_id'))
        if not reference:
            return jsonify({"error": "層別或參考紀錄 ID 無效"}), 400
        if not os.path.isfile(reference):
            return jsonify({"error": f"{layer} 尚未建立參考圖面"}), 404
    try:
        supplied_sample_id = validate_sample_id(data['sample_id']) if 'sample_id' in data else None
        with Image.open(reference) as image:
            regions = validate_regions(json.loads(image.info['regions']), *image.size)
            saved_analysis = json.loads(image.info['analysis']) if 'analysis' in image.info else None
            stored_thresholds = saved_analysis.get('thresholds') if isinstance(saved_analysis, dict) else None
            if stored_thresholds is None and 'thresholds' in image.info:
                stored_thresholds = json.loads(image.info['thresholds'])
            thresholds = validate_thresholds(stored_thresholds)
            sample_id = (supplied_sample_id if supplied_sample_id is not None
                         else validate_sample_id(image.info.get('sample_id', '')))
            original = np.array(image.convert('RGB'))
        selected_pixels = geometry_mask(regions, original.shape[1], original.shape[0])
        generated, weld_similarity = simulate_weld(original, selected_pixels)
        if isinstance(regions, dict):
            sample_mask = polygon_mask(regions['sample'], original.shape[1], original.shape[0])
            hole = np.zeros(original.shape[:2], dtype=bool)
            if regions['mode'] == 'ring':
                hole = polygon_mask(regions['weld'][1], original.shape[1], original.shape[0]) & ~selected_pixels
            outside = (~sample_mask & ~selected_pixels) | hole
            inside = sample_mask & ~selected_pixels & ~hole
            if outside.any():
                generated[outside] = generate_background(original, outside)[0][outside]
            if inside.any():
                inside_rng = np.random.default_rng()
                generated[inside] = generate_background(
                    original, inside, band=(98, 99), target_difference=inside_rng.uniform(0.01, 0.02))[0][inside]
            background_similarity = rgb_similarity(original[~selected_pixels], generated[~selected_pixels]) \
                if (~selected_pixels).any() else None
        else:
            background, background_similarity = generate_background(original, ~selected_pixels)
            generated[~selected_pixels] = background[~selected_pixels]
        similarity = rgb_similarity(original, generated)
        simulated_rate = int(np.random.default_rng().integers(8800, 9801)) / 100
        filename = f'simulated-{layer}-{uuid.uuid4().hex}.png'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('regions', json.dumps(regions))
        metadata.add_text('similarity', str(similarity))
        metadata.add_text('weld_similarity', str(weld_similarity))
        metadata.add_text('background_similarity', json.dumps(background_similarity))
        metadata.add_text('thresholds', json.dumps(thresholds))
        metadata.add_text('sample_id', sample_id)
        metadata.add_text('simulated_rate', str(simulated_rate))
        Image.fromarray(generated).save(filepath, format='PNG', pnginfo=metadata)
        return jsonify({
            "filename": filename,
            "filepath": filepath,
            "url": f"/uploads/{filename}",
            "preview_url": f"/preview/{filename}",
            "regions": regions,
            "similarity": similarity,
            "weld_similarity": weld_similarity,
            "background_similarity": background_similarity,
            "thresholds": thresholds,
            "sample_id": sample_id,
            "simulated_rate": simulated_rate
        })
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"模擬參數無效: {e}"}), 400

@app.route('/simulation/<filename>')
def simulation_details(filename):
    filepath = uploaded_path(filename)
    if not filepath or not filename.startswith('simulated-') or not filename.endswith('.png'):
        return jsonify({"error": "模擬圖面不存在"}), 404
    try:
        with Image.open(filepath) as image:
            regions = validate_regions(json.loads(image.info['regions']), *image.size)
            similarity = float(image.info['similarity'])
            weld_similarity = float(image.info['weld_similarity']) if 'weld_similarity' in image.info else None
            background_similarity = json.loads(image.info['background_similarity']) if 'background_similarity' in image.info else None
            thresholds = validate_thresholds(json.loads(image.info['thresholds'])) if 'thresholds' in image.info else None
            sample_id = validate_sample_id(image.info.get('sample_id', ''))
            simulated_rate = float(image.info['simulated_rate']) if 'simulated_rate' in image.info else None
            if simulated_rate is not None and (not math.isfinite(simulated_rate) or not 88 <= simulated_rate <= 98):
                raise ValueError('隨機模擬值無效')
        return jsonify({
            "filepath": os.path.join(app.config['UPLOAD_FOLDER'], filename),
            "preview_url": f"/preview/{filename}",
            "regions": regions,
            "similarity": similarity,
            "weld_similarity": weld_similarity,
            "background_similarity": background_similarity,
            "thresholds": thresholds,
            "sample_id": sample_id,
            "simulated_rate": simulated_rate
        })
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"模擬圖面載入失敗: {e}"}), 400

def connected_components(mask):
    visited = np.zeros_like(mask, dtype=bool)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if mask[y, x] and not visited[y, x]:
                visited[y, x] = True
                stack = [(y, x)]
                coords = []
                while stack:
                    cy, cx = stack.pop()
                    coords.append((cy, cx))
                    for ny, nx in ((cy+1, cx), (cy-1, cx), (cy, cx+1), (cy, cx-1)):
                        if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
                yield coords

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        filepath = data.get('filepath')
        
        if not filepath or not os.path.exists(filepath):
            return jsonify({"error": f"文件不存在"}), 400
        
        source = analysis_source(filepath)
        with Image.open(source) as image:
            is_simulation = os.path.basename(source).startswith('simulated-')
            thresholds = (validate_thresholds(json.loads(image.info['thresholds']) if 'thresholds' in image.info else None)
                          if is_simulation else DEFAULT_THRESHOLDS.copy())
            img = image.convert('RGB')
        img_array = np.array(img)
        height, width = img_array.shape[:2]
        
        regions = data.get('regions')
        if regions is None:
            scale = float(data.get('scale', 1))
            if not math.isfinite(scale) or scale <= 0:
                return jsonify({"error": "縮放比例無效"}), 400
            regions = [{key: rect[key] / scale for key in ('x', 'y', 'w', 'h')}
                       for rect in (data['rect1'], data['rect2'])]
        try:
            regions = validate_regions(regions, width, height)
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            return jsonify({"error": f"焊接區域無效: {e}"}), 400
        
        def analyze_region(region, hole=None):
            (x1, y1, x2, y2), selected = region_mask(region)
            if hole:
                (hx1, hy1, hx2, hy2), hole_mask = region_mask(hole)
                selected[hy1-y1:hy2-y1, hx1-x1:hx2-x1] &= ~hole_mask
            
            roi = img_array[y1:y2, x1:x2]
            roi_height, roi_width = roi.shape[:2]
            
            blue_mask = selected & blue_pixel_mask(roi)
            
            blue_pixels = np.sum(blue_mask)
            total_pixels = np.sum(selected)
            
            anomaly_mask = selected & ~blue_mask
            anomalies = []
            for component in connected_components(anomaly_mask):
                anomaly_pixels = len(component)
                if is_simulation or anomaly_pixels > 5:
                    coords = np.array(component).T
                    min_y, max_y = coords[0].min(), coords[0].max()
                    min_x, max_x = coords[1].min(), coords[1].max()
                    
                    anomaly_width = max_x - min_x + 1
                    anomaly_height = max_y - min_y + 1
                    dist_to_edge = distance_to_boundary(
                        region, coords[1] + x1 + 0.5, coords[0] + y1 + 0.5)
                    if hole:
                        dist_to_edge = min(dist_to_edge, distance_to_boundary(
                            hole, coords[1] + x1 + 0.5, coords[0] + y1 + 0.5))
                    
                    if is_simulation or anomaly_width > 10 or anomaly_height > 10:
                        anomalies.append({
                            "pixels": int(anomaly_pixels),
                            "width": anomaly_width,
                            "height": anomaly_height,
                            "dist_to_edge": dist_to_edge
                        })
            
            return {
                "blue_pixels": int(blue_pixels),
                "total_pixels": int(total_pixels),
                "roi_width": roi_width,
                "roi_height": roi_height,
                "anomalies": anomalies
            }
        
        parts = regions['weld'] if isinstance(regions, dict) else regions
        is_ring = isinstance(regions, dict) and regions['mode'] == 'ring'
        result1 = analyze_region(parts[0], parts[1] if is_ring else None)
        result2 = analyze_region(parts[1]) if len(parts) == 2 and not is_ring else None
        
        if result1 is None and result2 is None:
            return jsonify({"error": "焊接區域為空"}), 400
        
        total_blue = (result1["blue_pixels"] if result1 else 0) + (result2["blue_pixels"] if result2 else 0)
        total_pixels = (result1["total_pixels"] if result1 else 0) + (result2["total_pixels"] if result2 else 0)
        
        measured_percentage = total_blue / total_pixels * 100 if total_pixels > 0 else 0
        normal_percentage = round(measured_percentage, 2)
        
        condition_1 = (measured_percentage if is_simulation else normal_percentage) > thresholds['brazing_rate_min']
        
        condition_2 = True
        condition_2_details = ""
        
        if result1:
            threshold_width_1 = result1["roi_width"] * thresholds['defect_width_max'] / 100
            for anomaly in result1["anomalies"]:
                if anomaly["width"] > threshold_width_1:
                    condition_2 = False
                    condition_2_details = f"區1異常寬{anomaly['width']}px>{threshold_width_1:.0f}px"
                    break
        
        if condition_2 and result2:
            threshold_width_2 = result2["roi_width"] * thresholds['defect_width_max'] / 100
            for anomaly in result2["anomalies"]:
                if anomaly["width"] > threshold_width_2:
                    condition_2 = False
                    condition_2_details = f"區2異常寬{anomaly['width']}px>{threshold_width_2:.0f}px"
                    break
        
        if condition_2:
            condition_2_details = ""
        
        condition_3 = True
        condition_3_details = ""
        
        def check_condition_3(result, region_idx):
            if result is None:
                return True, ""
            
            roi_width_px = result["roi_width"]
            frame_width_mm = 2.5
            mm_per_px = frame_width_mm / roi_width_px if roi_width_px > 0 else 1
            
            threshold_size_px = thresholds['defect_size_min'] / mm_per_px
            min_dist_px = thresholds['edge_distance_min'] / mm_per_px
            
            for anomaly in result["anomalies"]:
                anomaly_size = max(anomaly["width"], anomaly["height"])
                
                if anomaly_size > threshold_size_px:
                    if anomaly["dist_to_edge"] < min_dist_px:
                        return False, f"區{region_idx}有大異常({anomaly_size:.1f}px)距邊{anomaly['dist_to_edge']:.1f}px<{thresholds['edge_distance_min']}mm"
            
            return True, ""
        
        cond3_result1, cond3_msg1 = check_condition_3(result1, 1)
        cond3_result2, cond3_msg2 = check_condition_3(result2, 2)
        
        condition_3 = cond3_result1 and cond3_result2
        condition_3_details = cond3_msg1 or cond3_msg2 or ""
        
        return jsonify({
            "normal_percentage": normal_percentage,
            "condition_1": condition_1,
            "condition_2": condition_2,
            "condition_2_details": condition_2_details,
            "condition_3": condition_3,
            "condition_3_details": condition_3_details
        })
        
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"分析失敗: {e}"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("🚀 焊接分析服務啟動...")
    print("訪問: http://localhost:5000")
    print("上傳與分析資料: " + app.config['UPLOAD_FOLDER'])
    print("參考圖面紀錄: " + app.config['REFERENCE_FOLDER'])
    app.run(debug=False, port=5000, use_reloader=False)










