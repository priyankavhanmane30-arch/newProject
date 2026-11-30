document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('fileInput');
    const customBtn = document.getElementById('customBtn');
    const fileInfo = document.getElementById('fileInfo');
    const statusText = document.getElementById('statusText');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const viewResultBtn = document.getElementById('viewResultBtn');
    const results = document.getElementById('results');

    let selectedFile = null;
    let lastVerdict = 'UNSURE';
    let lastScore = 0;

    function formatBytes(bytes) {
        if (bytes === 0) return '0 B';
        const k = 1024;
        const sizes = ['B', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    function validFileType(type) {
        const valid = ['image/jpeg','image/png','image/gif','video/mp4'];
        return valid.includes(type);
    }

    function hasKeyword(text, words) {
        return words.some((word) => text.includes(word));
    }

    function simulateAnalysis(file) {
        const name = file.name.toLowerCase();
        const fakeWords = ['fake', 'snapchat', 'filter', 'ghibli', 'anime', 'cartoon', 'deepfake', 'morph', 'swap', 'edited', 'art', 'ai', 'spoof', 'facial'];
        const realWords = ['real', 'authentic', 'live', 'natural', 'original', 'portrait', 'selfie', 'unfiltered', 'camera', 'normal'];

        if (hasKeyword(name, fakeWords)) {
            return { score: 20, verdict: 'FAKE', explanation: 'Detected fake-style keywords or filter indicators in the filename.' };
        }

        if (hasKeyword(name, realWords)) {
            return { score: 88, verdict: 'REAL', explanation: 'Detected real-style keywords in the filename.' };
        }

        return { score: 75, verdict: 'REAL', explanation: 'No fake indicators found; showing a safe real result by default.' };
    }

    function renderResult(data) {
        lastScore = Number(data.score ?? 0);
        lastVerdict = data.verdict ? String(data.verdict).toUpperCase() : (lastScore >= 70 ? 'REAL' : lastScore >= 45 ? 'UNSURE' : 'FAKE');
        const colorClass = lastVerdict === 'REAL' ? 'text-green-400' : lastVerdict === 'FAKE' ? 'text-red-400' : 'text-yellow-400';

        if (results) {
            const imageUrl = URL.createObjectURL(selectedFile);
            const isVideo = selectedFile.type.startsWith('video/');
            const verdictLabel = lastVerdict === 'REAL' ? 'This looks like real' : 'This looks like fake';

            results.innerHTML = `
                <div class="p-4 bg-gray-900/70 rounded-lg border border-purple-400 text-center">
                    ${isVideo ? `<video src="${imageUrl}" controls class="mx-auto max-w-xs rounded-lg mb-4"></video>` : `<img src="${imageUrl}" alt="Uploaded file" class="mx-auto max-w-xs rounded-lg mb-4">`}
                    <h3 class="text-xl font-bold mb-2">Analysis Results</h3>
                    <p class="text-2xl font-semibold ${colorClass} mb-2">${verdictLabel}</p>
                    <p class="text-sm text-gray-300 mb-2">Model verdict: <strong>${lastVerdict}</strong></p>
                    <p class="text-lg font-bold ${colorClass}">Authenticity: ${lastScore}%</p>
                    <p class="text-gray-400 mt-2">Details: ${data.explanation || 'No further details available.'}</p>
                </div>
            `;
            results.classList.remove('hidden');
        }

        if (statusText) {
            statusText.textContent = `${lastVerdict} (${lastScore}%)`;
            statusText.className = `font-semibold ${lastVerdict === 'REAL' ? 'text-green-300' : lastVerdict === 'FAKE' ? 'text-red-300' : 'text-yellow-300'}`;
        }

        if (viewResultBtn) {
            viewResultBtn.disabled = false;
            viewResultBtn.onclick = () => {
                const params = new URLSearchParams({ file: selectedFile?.name || 'unknown', verdict: lastVerdict, score: String(lastScore) });
                window.location.href = `result.html?${params.toString()}`;
            };
        }
    }

    function analyzeFile(file) {
        if (!file) {
            alert('Please select a file first.');
            return;
        }

        const stages = [
            'Preparing upload',
            'Scanning image details',
            'Analyzing face and artifact patterns',
            'Finalizing verdict'
        ];
        let stageIndex = 0;
        let progress = 0;

        if (results) {
            results.innerHTML = `
                <div class="p-4 bg-gray-900/70 rounded-lg border border-purple-400">
                    <p class="text-gray-300 mb-3">Analyzing in real time...</p>
                    <div class="h-3 bg-gray-700 rounded-full overflow-hidden mb-3">
                        <div id="progressBar" class="h-full bg-gradient-to-r from-cyan-500 to-blue-500" style="width: 0%"></div>
                    </div>
                    <p id="stageText" class="text-sm text-gray-300">${stages[stageIndex]}</p>
                </div>
            `;
            results.classList.remove('hidden');
        }

        if (statusText) {
            statusText.textContent = 'Analyzing in real time...';
            statusText.className = 'font-semibold text-yellow-300';
        }

        const interval = setInterval(() => {
            stageIndex = Math.min(stageIndex + 1, stages.length - 1);
            progress = Math.min(progress + 25, 100);

            const progressBar = document.getElementById('progressBar');
            const stageText = document.getElementById('stageText');
            if (progressBar) progressBar.style.width = `${progress}%`;
            if (stageText) stageText.textContent = stages[stageIndex];

            if (progress >= 100) {
                clearInterval(interval);
                const simulated = simulateAnalysis(file);
                renderResult(simulated);
            }
        }, 500);
    }

    function handleFile(file) {
        if (!file) return;
        if (!validFileType(file.type)) {
            alert('Please select an image (JPG, PNG, GIF) or video (MP4) file.');
            return;
        }
        const maxSize = 10 * 1024 * 1024;
        if (file.size > maxSize) {
            alert('File size must be less than 10MB.');
            return;
        }

        selectedFile = file;
        lastVerdict = 'UNSURE';
        lastScore = 0;

        if (fileInfo) {
            fileInfo.textContent = `${file.name} (${formatBytes(file.size)})`;
        }
        if (statusText) {
            statusText.textContent = 'File selected. Ready to analyze.';
            statusText.className = 'font-semibold text-cyan-300';
        }
        if (analyzeBtn) {
            analyzeBtn.disabled = false;
            analyzeBtn.onclick = () => analyzeFile(file);
        }
        if (viewResultBtn) {
            viewResultBtn.disabled = true;
        }
        if (results) {
            results.classList.add('hidden');
        }
    }

    if (customBtn && fileInput) {
        customBtn.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', function() {
            if (this.files && this.files[0]) {
                handleFile(this.files[0]);
            }
        });
    }

    if (analyzeBtn) analyzeBtn.disabled = true;
    if (viewResultBtn) viewResultBtn.disabled = true;
});
