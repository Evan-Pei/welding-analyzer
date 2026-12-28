#!/usr/bin/env python3
import io
import json
import math
import os
import traceback
import uuid

import numpy as np
from flask import Flask, request, jsonify, send_file, send_from_directory
from PIL import Image, PngImagePlugin
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['REFERENCE_FOLDER'] = 'references'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REFERENCE_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}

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
            .canvas-tools { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
            .canvas-viewport { width: 100%; height: calc(100% - 45px); overflow: auto; }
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
            .pass { color: #2e7d32; }
            .fail { color: #c62828; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="upload-section">
                <label>Sample ID:</label>
                <input type="text" id="sampleId" placeholder="輸入 Sample ID">
                <label for="layerSelect">選擇層別:</label>
                <select id="layerSelect">
                    <option value="SP">SP</option>
                    <option value="T1">T1</option>
                </select>
                <input type="file" id="fileInput" accept="image/png,image/jpeg,image/bmp,image/tiff,.tif,.tiff">
                <button onclick="uploadImage()">上傳圖片</button>
                <button onclick="createReference()" id="referenceBtn" disabled>建立參考圖面</button>
                <button onclick="simulateImage()" id="simulateBtn" disabled>模擬出圖</button>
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
            let drag = null;
            let displayScale = 1;
            const viewport = document.getElementById('viewport');
            const params = new URLSearchParams(window.location.search);
            const simulationFile = params.get('simulation');
            const regionStorageKey = simulationFile ? 'simulationRects:' + simulationFile : 'savedRects';

            if (simulationFile) {
                document.title = '模擬圖面分析';
                document.getElementById('sampleIdDisplay').textContent = '模擬圖面';
                for (const id of ['sampleId', 'fileInput', 'layerSelect', 'referenceBtn', 'simulateBtn']) {
                    document.getElementById(id).disabled = true;
                }
                document.querySelector('button[onclick="uploadImage()"]').disabled = true;
                fetch('/simulation/' + encodeURIComponent(simulationFile))
                    .then(r => r.json().then(d => {
                        if (!r.ok) throw new Error(d.error || '模擬圖面載入失敗');
                        return d;
                    }))
                    .then(d => {
                        const image = new Image();
                        image.onload = () => {
                            filepath = d.filepath;
                            img = image;
                            loadRects();
                            setupCanvas(regions.length === 2 ? regions : d.regions);
                            document.getElementById('analyzeBtn').disabled = false;
                            document.getElementById('sampleIdDisplay').textContent =
                                '模擬圖面｜RGB 近似度: ' + d.similarity.toFixed(2) + '%';
                            document.getElementById('results').textContent = '模擬圖面已載入，可獨立縮放、調整區域及分析';
                        };
                        image.onerror = () => {
                            document.getElementById('results').textContent = '模擬圖面載入失敗';
                        };
                        image.src = d.preview_url;
                    })
                    .catch(e => { document.getElementById('results').textContent = e.message; });
            } else {
                document.getElementById('layerSelect').addEventListener('change', refreshReferenceStatus);
                refreshReferenceStatus();
            }
            
            function loadRects() {
                const saved = localStorage.getItem(regionStorageKey);
                if (saved) {
                    try {
                        const parsed = JSON.parse(saved);
                        if (Array.isArray(parsed) && parsed.length === 2) {
                            regions = parsed.map(toPolygon);
                        }
                    } catch (e) { console.error('讀取選取區域失敗:', e); }
                }
            }
            
            function saveRects() {
                localStorage.setItem(regionStorageKey, JSON.stringify(regions));
            }

            function toPolygon(region) {
                if (region.points) return region;
                const {x, y, w, h} = region;
                return {points: [{x, y}, {x: x+w, y}, {x: x+w, y: y+h}, {x, y: y+h}]};
            }
            
            function uploadImage() {
                const file = document.getElementById('fileInput').files[0];
                if (!file) { alert('請選擇圖片'); return; }
                
                const sampleId = document.getElementById('sampleId').value || 'N/A';
                document.getElementById('sampleIdDisplay').textContent = `Sample ID: ${sampleId}`;
                
                loadRects();
                
                const formData = new FormData();
                formData.append('file', file);
                
                fetch('/upload', {method: 'POST', body: formData})
                    .then(r => r.json())
                    .then(d => {
                        if (d.error) { alert(d.error); return; }
                        filepath = d.filepath;
                        const imgObj = new Image();
                        imgObj.crossOrigin = 'anonymous';
                        imgObj.onload = () => {
                            img = imgObj;
                            setupCanvas();
                            drawCanvas();
                            saveRects();
                            document.getElementById('analyzeBtn').disabled = false;
                            document.getElementById('referenceBtn').disabled = false;
                            document.getElementById('results').innerHTML = '已加載圖片，調整兩個選取區域後點擊分析';
                        };
                        imgObj.onerror = () => alert('圖片載入失敗，請確認檔案格式正確');
                        imgObj.src = d.preview_url;
                    })
                    .catch(e => alert('上傳失敗: ' + e));
            }

            function getImageRegions() {
                return regions;
            }

            function refreshReferenceStatus() {
                const layer = document.getElementById('layerSelect').value;
                fetch(`/reference/${layer}`)
                    .then(r => r.json())
                    .then(d => {
                        document.getElementById('simulateBtn').disabled = !d.exists;
                    })
                    .catch(e => {
                        document.getElementById('simulateBtn').disabled = true;
                        console.error('參考圖面狀態查詢失敗:', e);
                    });
            }

            function createReference() {
                if (!filepath || !img) {
                    alert('請先上傳圖片');
                    return;
                }
                fetch('/reference', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        filepath: filepath,
                        layer: document.getElementById('layerSelect').value,
                        regions: getImageRegions()
                    })
                })
                .then(r => r.json().then(d => {
                    if (!r.ok) throw new Error(d.error || '建立參考圖面失敗');
                    return d;
                }))
                .then(() => {
                    document.getElementById('simulateBtn').disabled = false;
                    document.getElementById('results').textContent = '參考圖面已建立，可按「模擬出圖」產生隨機圖面';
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
                    body: JSON.stringify({
                        layer: document.getElementById('layerSelect').value
                    })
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
            
            function setupCanvas(referenceRegions = null) {
                if (referenceRegions) regions = referenceRegions.map(toPolygon);
                if (regions.length !== 2 || regions.some(r =>
                    !Array.isArray(r.points) || r.points.length < 3 ||
                    r.points.some(p => !Number.isFinite(p.x) || !Number.isFinite(p.y) ||
                                       p.x < 0 || p.y < 0 || p.x > img.width || p.y > img.height))) {
                    regions = [
                        {x: img.width * 0.05, y: img.height * 0.2, w: img.width * 0.4, h: img.height * 0.6},
                        {x: img.width * 0.55, y: img.height * 0.2, w: img.width * 0.4, h: img.height * 0.6}
                    ].map(toPolygon);
                }
                saveRects();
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
                for (const region of regions) {
                    ctx.beginPath();
                    region.points.forEach((p, i) => {
                        if (i === 0) ctx.moveTo(p.x * displayScale, p.y * displayScale);
                        else ctx.lineTo(p.x * displayScale, p.y * displayScale);
                    });
                    ctx.closePath();
                    ctx.fillStyle = 'rgba(255, 215, 0, 0.1)';
                    ctx.fill();
                    ctx.strokeStyle = '#FFD700';
                    ctx.lineWidth = 3;
                    ctx.stroke();
                    for (const p of region.points) {
                        ctx.fillStyle = '#FF0000';
                        ctx.fillRect(p.x * displayScale - 5, p.y * displayScale - 5, 10, 10);
                        ctx.strokeStyle = '#FFFFFF';
                        ctx.lineWidth = 1;
                        ctx.strokeRect(p.x * displayScale - 5, p.y * displayScale - 5, 10, 10);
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

            canvas.onpointerdown = e => {
                if (!img || e.button !== 0 || e.detail > 1) return;
                const p = mousePoint(e);
                for (let i = regions.length - 1; i >= 0; i--) {
                    const points = regions[i].points;
                    const index = points.findIndex(v => Math.hypot(v.x-p.x, v.y-p.y) <= 10/displayScale);
                    if (index >= 0 || containsPoint(points, p)) {
                        drag = {region: i, index, last: p};
                        canvas.setPointerCapture(e.pointerId);
                        return;
                    }
                }
            };

            canvas.onpointermove = e => {
                if (!drag) return;
                const p = mousePoint(e), points = regions[drag.region].points;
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
                if (!img) return;
                const p = mousePoint(e);
                let closest = null;
                regions.forEach((region, r) => region.points.forEach((a, i) => {
                    const projection = segmentProjection(p, a, region.points[(i+1) % region.points.length]);
                    if (projection.t > 0.01 && projection.t < 0.99 &&
                        projection.distance <= 10/displayScale && (!closest || projection.distance < closest.distance)) {
                        closest = {...projection, r, i};
                    }
                }));
                if (closest) {
                    regions[closest.r].points.splice(closest.i + 1, 0, {x: closest.x, y: closest.y});
                    drawCanvas();
                    saveRects();
                }
            };
            
            function analyzeImage() {
                if (!filepath || !img) {
                    alert('請先上傳圖片');
                    return;
                }
                
                document.getElementById('results').innerHTML = '分析中...';
                
                fetch('/analyze', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        filepath: filepath,
                        regions: getImageRegions()
                    })
                })
                .then(r => r.json())
                .then(d => {
                    const resultsDiv = document.getElementById('results');
                    if (d.error) {
                        resultsDiv.innerHTML = `<div class="result-item fail"><div class="result-label fail">❌ 錯誤</div><div class="result-value">${d.error}</div></div>`;
                        return;
                    }
                    resultsDiv.innerHTML = `
                        <div class="result-item ${d.condition_1 ? 'pass' : 'fail'}">
                            <div class="result-label">Rule 1: Brazing rate>85%</div>
                            <div class="result-value">${d.normal_percentage}% ${d.condition_1 ? '<span class="pass">✓ PASS</span>' : '<span class="fail">✗ FAIL</span>'}</div>
                        </div>
                        <div class="result-item ${d.condition_2 ? 'pass' : 'fail'}">
                            <div class="result-label">Rule 2: Defect width<20% of brazing width</div>
                            <div class="result-value">${d.condition_2 ? '<span class="pass">✓ PASS</span>' : '<span class="fail">✗ FAIL</span>'}<br/>${d.condition_2_details}</div>
                        </div>
                        <div class="result-item ${d.condition_3 ? 'pass' : 'fail'}">
                            <div class="result-label">Rule 3: For defect>0.4mm in diameter, distance>1mm to outer boundary</div>
                            <div class="result-value">${d.condition_3 ? '<span class="pass">✓ PASS</span>' : '<span class="fail">✗ FAIL</span>'}<br/>${d.condition_3_details}</div>
                        </div>
                    `;
                })
                .catch(e => {
                    document.getElementById('results').innerHTML = `<div class="result-item fail"><div class="result-label fail">❌ 分析失敗</div><div class="result-value">${e.message}</div></div>`;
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
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    return jsonify({"filepath": filepath, "url": f"/uploads/{filename}", "preview_url": f"/preview/{filename}"})

def reference_path(layer):
    if layer not in ('SP', 'T1'):
        return None
    return os.path.join(app.config['REFERENCE_FOLDER'], f'{layer}.png')

def validate_regions(regions, width, height):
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
    path = reference_path(layer)
    if not path:
        return jsonify({"error": "不支持的層別"}), 400
    return jsonify({"exists": os.path.isfile(path)})

@app.route('/reference', methods=['POST'])
def create_reference():
    data = request.get_json(silent=True) or {}
    filepath = data.get('filepath', '')
    layer = data.get('layer')
    destination = reference_path(layer)
    if not destination:
        return jsonify({"error": "不支持的層別"}), 400
    if not isinstance(filepath, str) or not filepath:
        return jsonify({"error": "請先上傳有效圖片"}), 400
    source = uploaded_path(os.path.basename(filepath))
    if not source or os.path.realpath(source) != os.path.realpath(filepath):
        return jsonify({"error": "請先上傳有效圖片"}), 400
    try:
        with Image.open(source) as image:
            regions = validate_regions(data.get('regions'), *image.size)
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text('regions', json.dumps(regions))
            image.convert('RGB').save(destination, format='PNG', pnginfo=metadata)
        return jsonify({"message": "參考圖面已建立", "layer": layer})
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"建立參考圖面失敗: {e}"}), 400

def rgb_similarity(original, generated):
    difference = np.abs(original.astype(np.int16) - generated.astype(np.int16)).mean()
    return float(100 * (1 - difference / 255))

def generate_similar_image(original, selected):
    rng = np.random.default_rng()
    height, width = original.shape[:2]
    noise = rng.integers(0, 256, (max(2, height // 24), max(2, width // 24), 3), dtype=np.uint8)
    smooth = np.asarray(Image.fromarray(noise).resize((width, height), Image.BICUBIC))
    source = original[selected].astype(np.int16)
    amplitude = 32 + smooth[selected].astype(float) / 255 * 32
    direction = np.where(source <= 127, 1, -1)
    maximum_difference = float(amplitude.sum() / original.size / 255)
    upper = min(0.099, maximum_difference * 0.95)
    if upper <= 0.0101:
        raise ValueError("焊接區域太小，無法在保留區域外原圖及小幅色差下達到 90～99% 近似度，請擴大選取區域")
    target = rng.uniform(0.0101, upper)
    low, high = 0.0, 1.0
    generated = original.copy()
    for _ in range(24):
        factor = (low + high) / 2
        delta = np.rint(amplitude * factor).astype(np.int16)
        if delta.sum() / original.size / 255 < target:
            low = factor
        else:
            high = factor
    generated[selected] = (source + delta * direction).astype(np.uint8)
    similarity = rgb_similarity(original, generated)
    if not 90 <= similarity <= 99:
        raise ValueError("無法產生符合 90～99% RGB 近似度的圖面，請調整選取區域")
    return generated, similarity

@app.route('/simulate', methods=['POST'])
def simulate():
    data = request.get_json(silent=True) or {}
    layer = data.get('layer')
    reference = reference_path(layer)
    if not reference:
        return jsonify({"error": "不支持的層別"}), 400
    if not os.path.isfile(reference):
        return jsonify({"error": f"{layer} 尚未建立參考圖面"}), 404
    try:
        with Image.open(reference) as image:
            regions = validate_regions(json.loads(image.info['regions']), *image.size)
            original = np.array(image.convert('RGB'))
        selected_pixels = np.zeros(original.shape[:2], dtype=bool)
        for region in regions:
            (x1, y1, x2, y2), selected = region_mask(region)
            selected_pixels[y1:y2, x1:x2] |= selected
        generated, similarity = generate_similar_image(original, selected_pixels)
        filename = f'simulated-{layer}-{uuid.uuid4().hex}.png'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('regions', json.dumps(regions))
        metadata.add_text('similarity', str(similarity))
        Image.fromarray(generated).save(filepath, format='PNG', pnginfo=metadata)
        return jsonify({
            "filename": filename,
            "filepath": filepath,
            "url": f"/uploads/{filename}",
            "preview_url": f"/preview/{filename}",
            "regions": regions,
            "similarity": similarity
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
        return jsonify({
            "filepath": os.path.join(app.config['UPLOAD_FOLDER'], filename),
            "preview_url": f"/preview/{filename}",
            "regions": regions,
            "similarity": similarity
        })
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"模擬圖面載入失敗: {e}"}), 400

def label_connected_components(mask):
    labeled = np.zeros_like(mask, dtype=int)
    label_num = 0
    
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            if mask[y, x] and labeled[y, x] == 0:
                label_num += 1
                stack = [(y, x)]
                while stack:
                    cy, cx = stack.pop()
                    if 0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1]:
                        if mask[cy, cx] and labeled[cy, cx] == 0:
                            labeled[cy, cx] = label_num
                            stack.extend([(cy+1, cx), (cy-1, cx), (cy, cx+1), (cy, cx-1)])
    
    return labeled, label_num

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        filepath = data.get('filepath')
        
        if not filepath or not os.path.exists(filepath):
            return jsonify({"error": f"文件不存在"}), 400
        
        img = Image.open(filepath).convert('RGB')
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
            region1, region2 = validate_regions(regions, width, height)
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            return jsonify({"error": f"焊接區域無效: {e}"}), 400
        
        def analyze_region(region):
            (x1, y1, x2, y2), selected = region_mask(region)
            
            roi = img_array[y1:y2, x1:x2]
            roi_height, roi_width = roi.shape[:2]
            
            blue_mask = np.zeros((roi_height, roi_width), dtype=bool)
            
            for y in range(roi_height):
                for x in range(roi_width):
                    r, g, b = (int(value) for value in roi[y, x])
                    if selected[y, x] and b > 100 and b > r + 40 and b > g + 40:
                        blue_mask[y, x] = True
            
            blue_pixels = np.sum(blue_mask)
            total_pixels = np.sum(selected)
            
            anomaly_mask = selected & ~blue_mask
            labeled, num_features = label_connected_components(anomaly_mask)
            
            anomalies = []
            for i in range(1, num_features + 1):
                anomaly_region = (labeled == i)
                anomaly_pixels = np.sum(anomaly_region)
                
                if anomaly_pixels > 5:
                    coords = np.where(anomaly_region)
                    min_y, max_y = coords[0].min(), coords[0].max()
                    min_x, max_x = coords[1].min(), coords[1].max()
                    
                    anomaly_width = max_x - min_x + 1
                    anomaly_height = max_y - min_y + 1
                    dist_to_edge = distance_to_boundary(
                        region, coords[1] + x1 + 0.5, coords[0] + y1 + 0.5)
                    
                    if anomaly_width > 10 or anomaly_height > 10:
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
        
        result1 = analyze_region(region1)
        result2 = analyze_region(region2)
        
        if result1 is None and result2 is None:
            return jsonify({"error": "焊接區域為空"}), 400
        
        total_blue = (result1["blue_pixels"] if result1 else 0) + (result2["blue_pixels"] if result2 else 0)
        total_pixels = (result1["total_pixels"] if result1 else 0) + (result2["total_pixels"] if result2 else 0)
        
        normal_percentage = round((total_blue / total_pixels * 100), 2) if total_pixels > 0 else 0
        
        condition_1 = normal_percentage > 85
        
        condition_2 = True
        condition_2_details = ""
        
        if result1:
            threshold_width_1 = result1["roi_width"] * 0.2
            for anomaly in result1["anomalies"]:
                if anomaly["width"] > threshold_width_1:
                    condition_2 = False
                    condition_2_details = f"區1異常寬{anomaly['width']}px>{threshold_width_1:.0f}px"
                    break
        
        if condition_2 and result2:
            threshold_width_2 = result2["roi_width"] * 0.2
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
            
            threshold_size_px = 0.4 / mm_per_px
            min_dist_px = 1.0 / mm_per_px
            
            for anomaly in result["anomalies"]:
                anomaly_size = max(anomaly["width"], anomaly["height"])
                
                if anomaly_size > threshold_size_px:
                    if anomaly["dist_to_edge"] < min_dist_px:
                        return False, f"區{region_idx}有大異常({anomaly_size:.1f}px)距邊{anomaly['dist_to_edge']:.1f}px<1mm"
            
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
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("🚀 焊接分析服務啟動...")
    print("訪問: http://localhost:5000")
    app.run(debug=False, port=5000, use_reloader=False)










