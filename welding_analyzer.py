#!/usr/bin/env python3
import io
import json
import math
import os
import traceback
import uuid

import numpy as np
from flask import Flask, request, jsonify, send_file, send_from_directory
from PIL import Image, ImageFilter, PngImagePlugin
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
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                min-height: 0;
            }
            
            canvas {
                max-width: 100%;
                max-height: 100%;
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
                    <canvas id="canvas"></canvas>
                </div>
                <div class="results" id="results">等待圖片上傳...</div>
            </div>
        </div>
        <script>
            const canvas = document.getElementById('canvas');
            const ctx = canvas.getContext('2d');
            let img = null;
            let filepath = '';
            let rects = [{x: 100, y: 100, w: 300, h: 300}, {x: 450, y: 100, w: 300, h: 300}];
            let selectedRect = null;
            let dragHandle = null;
            let displayScale = 1;
            let lastMouseX = 0;
            let lastMouseY = 0;

            document.getElementById('layerSelect').addEventListener('change', refreshReferenceStatus);
            refreshReferenceStatus();
            
            function loadRects() {
                const saved = localStorage.getItem('savedRects');
                if (saved) {
                    try {
                        rects = JSON.parse(saved);
                    } catch (e) {}
                }
            }
            
            function saveRects() {
                localStorage.setItem('savedRects', JSON.stringify(getImageRegions()));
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
                            document.getElementById('results').innerHTML = '已加載圖片，調整矩形框後點擊分析';
                        };
                        imgObj.onerror = () => alert('圖片載入失敗，請確認檔案格式正確');
                        imgObj.src = d.preview_url;
                    })
                    .catch(e => alert('上傳失敗: ' + e));
            }

            function getImageRegions() {
                return rects.map(r => ({
                    x: r.x / displayScale,
                    y: r.y / displayScale,
                    w: r.w / displayScale,
                    h: r.h / displayScale
                }));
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
                    filepath = d.filepath;
                    const imgObj = new Image();
                    imgObj.onload = () => {
                        img = imgObj;
                        setupCanvas(d.regions);
                        drawCanvas();
                        document.getElementById('analyzeBtn').disabled = false;
                        document.getElementById('referenceBtn').disabled = false;
                        document.getElementById('results').textContent = '模擬圖面已產生，可調整矩形框後分析';
                    };
                    imgObj.onerror = () => alert('模擬圖面載入失敗');
                    imgObj.src = d.preview_url;
                })
                .catch(e => alert(e.message));
            }
            
            function setupCanvas(referenceRegions = null) {
                const wrapper = canvas.parentElement;
                const maxWidth = wrapper.clientWidth - 20;
                const maxHeight = wrapper.clientHeight - 20;
                
                const scaleX = maxWidth / img.width;
                const scaleY = maxHeight / img.height;
                displayScale = Math.min(scaleX, scaleY, 1);
                
                canvas.width = img.width * displayScale;
                canvas.height = img.height * displayScale;
                
                if (referenceRegions) {
                    rects = referenceRegions;
                } else if (!localStorage.getItem('savedRects') ||
                           rects.some(r => r.x >= img.width || r.y >= img.height)) {
                    rects = [
                        {x: img.width * 0.05, y: img.height * 0.2, w: img.width * 0.4, h: img.height * 0.6},
                        {x: img.width * 0.55, y: img.height * 0.2, w: img.width * 0.4, h: img.height * 0.6}
                    ];
                }
                rects.forEach(r => {
                    r.x *= displayScale;
                    r.y *= displayScale;
                    r.w *= displayScale;
                    r.h *= displayScale;
                });
                saveRects();
            }
            
            function drawCanvas() {
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                rects.forEach((r, i) => {
                    ctx.strokeStyle = '#FFD700';
                    ctx.lineWidth = 3;
                    ctx.strokeRect(r.x, r.y, r.w, r.h);
                    ctx.fillStyle = 'rgba(255, 215, 0, 0.1)';
                    ctx.fillRect(r.x, r.y, r.w, r.h);
                    drawHandles(r);
                });
            }
            
            function drawHandles(r) {
                const handleSize = 15;
                const handles = [
                    {x: r.x, y: r.y}, {x: r.x + r.w/2, y: r.y}, {x: r.x + r.w, y: r.y},
                    {x: r.x, y: r.y + r.h/2}, {x: r.x + r.w, y: r.y + r.h/2},
                    {x: r.x, y: r.y + r.h}, {x: r.x + r.w/2, y: r.y + r.h}, {x: r.x + r.w, y: r.y + r.h}
                ];
                
                handles.forEach(h => {
                    ctx.fillStyle = '#FF0000';
                    ctx.fillRect(h.x - handleSize/2, h.y - handleSize/2, handleSize, handleSize);
                    ctx.strokeStyle = '#FFFFFF';
                    ctx.lineWidth = 2;
                    ctx.strokeRect(h.x - handleSize/2, h.y - handleSize/2, handleSize, handleSize);
                });
            }
            
            function getHandleAt(rx, ry) {
                const handleSize = 25;
                const r = rects[selectedRect];
                const checks = {
                    'nw': () => rx >= r.x - handleSize && rx <= r.x + handleSize && ry >= r.y - handleSize && ry <= r.y + handleSize,
                    'ne': () => rx >= r.x + r.w - handleSize && rx <= r.x + r.w + handleSize && ry >= r.y - handleSize && ry <= r.y + handleSize,
                    'sw': () => rx >= r.x - handleSize && rx <= r.x + handleSize && ry >= r.y + r.h - handleSize && ry <= r.y + r.h + handleSize,
                    'se': () => rx >= r.x + r.w - handleSize && rx <= r.x + r.w + handleSize && ry >= r.y + r.h - handleSize && ry <= r.y + r.h + handleSize,
                    'n': () => rx >= r.x + handleSize && rx <= r.x + r.w - handleSize && ry >= r.y - handleSize && ry <= r.y + handleSize,
                    's': () => rx >= r.x + handleSize && rx <= r.x + r.w - handleSize && ry >= r.y + r.h - handleSize && ry <= r.y + r.h + handleSize,
                    'w': () => rx >= r.x - handleSize && rx <= r.x + handleSize && ry >= r.y + handleSize && ry <= r.y + r.h - handleSize,
                    'e': () => rx >= r.x + r.w - handleSize && rx <= r.x + r.w + handleSize && ry >= r.y + handleSize && ry <= r.y + r.h - handleSize,
                    'center': () => true
                };
                const handles = ['nw','n','ne','w','e','sw','s','se','center'];
                for (let h of handles) {
                    if (checks[h]()) return h;
                }
                return null;
            }
            
            canvas.onmousedown = (e) => {
                if (!img) return;
                const rect = canvas.getBoundingClientRect();
                const mx = e.clientX - rect.left;
                const my = e.clientY - rect.top;
                
                selectedRect = -1;
                for (let i = rects.length - 1; i >= 0; i--) {
                    const r = rects[i];
                    if (mx >= r.x - 25 && mx <= r.x + r.w + 25 && my >= r.y - 25 && my <= r.y + r.h + 25) {
                        selectedRect = i;
                        break;
                    }
                }
                
                if (selectedRect === -1) return;
                
                dragHandle = getHandleAt(mx, my);
                lastMouseX = mx;
                lastMouseY = my;
                canvas.style.cursor = dragHandle === 'center' ? 'grabbing' : 'move';
            };
            
            canvas.onmousemove = (e) => {
                if (!img || selectedRect === -1 || !dragHandle) return;
                const rect = canvas.getBoundingClientRect();
                const mx = e.clientX - rect.left;
                const my = e.clientY - rect.top;
                const r = rects[selectedRect];
                
                const dx = mx - lastMouseX;
                const dy = my - lastMouseY;
                
                if (dragHandle === 'nw') {
                    r.x += dx; r.y += dy; r.w -= dx; r.h -= dy;
                } else if (dragHandle === 'ne') {
                    r.y += dy; r.w += dx; r.h -= dy;
                } else if (dragHandle === 'sw') {
                    r.x += dx; r.w -= dx; r.h += dy;
                } else if (dragHandle === 'se') {
                    r.w += dx; r.h += dy;
                } else if (dragHandle === 'n') {
                    r.y += dy; r.h -= dy;
                } else if (dragHandle === 's') {
                    r.h += dy;
                } else if (dragHandle === 'w') {
                    r.x += dx; r.w -= dx;
                } else if (dragHandle === 'e') {
                    r.w += dx;
                } else if (dragHandle === 'center') {
                    r.x += dx; r.y += dy;
                }
                
                r.w = Math.max(50, r.w); 
                r.h = Math.max(50, r.h);
                r.x = Math.max(0, Math.min(r.x, canvas.width - r.w));
                r.y = Math.max(0, Math.min(r.y, canvas.height - r.h));
                
                lastMouseX = mx;
                lastMouseY = my;
                
                drawCanvas();
                saveRects();
            };
            
            canvas.onmouseup = () => { dragHandle = null; canvas.style.cursor = 'crosshair'; };
            canvas.onmouseleave = () => { dragHandle = null; canvas.style.cursor = 'crosshair'; };
            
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
                        scale: 1,
                        rect1: getImageRegions()[0],
                        rect2: getImageRegions()[1]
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
        x, y, w, h = (float(region[key]) for key in ('x', 'y', 'w', 'h'))
        if not all(math.isfinite(value) for value in (x, y, w, h)):
            raise ValueError("焊接區域座標無效")
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
        if w <= 0 or h <= 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("焊接區域不在圖面內")
        result.append({'x': x1, 'y': y1, 'w': x2 - x1, 'h': y2 - y1})
    return result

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
            generated = np.array(image.convert('RGB'))
        height, width = generated.shape[:2]
        for region in regions:
            x, y, w, h = (int(region[key]) for key in ('x', 'y', 'w', 'h'))
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            roi_height, roi_width = y2 - y1, x2 - x1
            rng = np.random.default_rng()
            coverage = rng.uniform(0.88, 0.99)
            noise = rng.random((max(2, roi_height // 24), max(2, roi_width // 24)))
            noise_image = Image.fromarray(np.uint8(noise * 255)).resize((roi_width, roi_height), Image.BICUBIC)
            noise_image = noise_image.filter(
                ImageFilter.GaussianBlur(radius=max(1, min(roi_width, roi_height) / 35))
            )
            blue_mask = np.asarray(noise_image) >= np.quantile(np.asarray(noise_image), 1 - coverage)
            region_pixels = generated[y1:y2, x1:x2]
            brightness = region_pixels.mean(axis=2)
            blue_pixels = np.stack((
                np.clip(brightness * 0.22, 15, 70),
                np.clip(brightness * 0.40, 35, 110),
                np.clip(brightness + 110, 150, 255)
            ), axis=2).astype(np.uint8)
            original_blue = ((region_pixels[:, :, 2].astype(int) > 100) &
                             (region_pixels[:, :, 2].astype(int) > region_pixels[:, :, 0].astype(int) + 40) &
                             (region_pixels[:, :, 2].astype(int) > region_pixels[:, :, 1].astype(int) + 40))
            defect_pixels = ~blue_mask & original_blue
            region_pixels[defect_pixels] = np.repeat(
                brightness[defect_pixels, None].astype(np.uint8), 3, axis=1
            )
            region_pixels[blue_mask] = blue_pixels[blue_mask]
        filename = f'simulated-{layer}-{uuid.uuid4().hex}.png'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        Image.fromarray(generated).save(filepath, format='PNG')
        return jsonify({
            "filepath": filepath,
            "url": f"/uploads/{filename}",
            "preview_url": f"/preview/{filename}",
            "regions": regions
        })
    except (OSError, KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"模擬參數無效: {e}"}), 400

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
        
        scale = data.get('scale', 1)
        rect1_data = data.get('rect1', {})
        rect2_data = data.get('rect2', {})
        
        def convert_region(rect):
            x1 = int(rect['x'] / scale)
            y1 = int(rect['y'] / scale)
            x2 = int((rect['x'] + rect['w']) / scale)
            y2 = int((rect['y'] + rect['h']) / scale)
            return [x1, y1, x2, y2]
        
        region1 = convert_region(rect1_data)
        region2 = convert_region(rect2_data)
        
        def analyze_region(region):
            x1, y1, x2, y2 = region
            x1, x2 = max(0, min(x1, x2)), min(width, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(height, max(y1, y2))
            
            if x2 <= x1 or y2 <= y1:
                return None
            
            roi = img_array[y1:y2, x1:x2]
            roi_height, roi_width = roi.shape[:2]
            
            blue_mask = np.zeros((roi_height, roi_width), dtype=bool)
            
            for y in range(roi_height):
                for x in range(roi_width):
                    r, g, b = roi[y, x]
                    if b > 100 and b > r + 40 and b > g + 40:
                        blue_mask[y, x] = True
            
            blue_pixels = np.sum(blue_mask)
            total_pixels = roi_height * roi_width
            
            anomaly_mask = ~blue_mask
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
                    dist_to_edge = min(min_x, roi_width - 1 - max_x, min_y, roi_height - 1 - max_y)
                    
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










