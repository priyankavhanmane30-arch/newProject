const express = require('express');
const cors = require('cors');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');
const mysql = require('mysql2/promise');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3000;

// CORS configuration
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Serve static files from public directory
app.use(express.static(path.join(__dirname, 'public')));

// Configure multer for file uploads
const uploadDir = path.join(__dirname, 'uploads');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}

const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => {
    const uniqueName = Date.now() + '-' + Math.round(Math.random() * 1e9) + path.extname(file.originalname);
    cb(null, uniqueName);
  }
});

const upload = multer({ storage });

// MySQL connection pool
const pool = mysql.createPool({
  host: process.env.DB_HOST || 'localhost',
  user: process.env.DB_USER || 'deepfake_user',
  password: process.env.DB_PASSWORD || 'deepfake_pass',
  database: process.env.DB_NAME || 'deepfake_db',
  waitForConnections: true,
  connectionLimit: 10,
  queueLimit: 0
});

// Test database connection on startup
pool.getConnection()
  .then(conn => {
    console.log('✅ MySQL connected successfully');
    conn.release();
  })
  .catch(err => {
    console.warn('⚠️ MySQL connection failed. App will run in analysis-only mode.');
    console.warn(`Error: ${err.message}`);
  });

/**
 * Run Python detection script using child_process.spawn
 * @param {string} filePath - Path to the media file
 * @returns {Promise<object>} Analysis results as JSON
 */
function runPythonDetection(filePath) {
  return new Promise((resolve, reject) => {
    const pythonScript = path.join(__dirname, 'detect.py');
    
    // Spawn Python process
    const pythonProcess = spawn('python', [pythonScript, filePath], {
      timeout: 120000, // 2 minute timeout
      maxBuffer: 10 * 1024 * 1024 // 10MB buffer
    });

    let stdout = '';
    let stderr = '';

    pythonProcess.stdout.on('data', (data) => {
      stdout += data.toString();
    });

    pythonProcess.stderr.on('data', (data) => {
      stderr += data.toString();
    });

    pythonProcess.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python script failed with code ${code}: ${stderr}`));
        return;
      }

      try {
        const result = JSON.parse(stdout);
        resolve(result);
      } catch (err) {
        reject(new Error(`Failed to parse Python output: ${err.message}`));
      }
    });

    pythonProcess.on('error', (err) => {
      reject(new Error(`Failed to spawn Python process: ${err.message}`));
    });
  });
}

/**
 * Save analysis result to database
 */
async function saveToDatabase(email, filename, analysis) {
  try {
    const connection = await pool.getConnection();
    
    const query = `
      INSERT INTO analysis_results 
      (email, input_filename, skin_score, face_score, body_score, final_status, created_at)
      VALUES (?, ?, ?, ?, ?, ?, NOW())
    `;
    
    await connection.execute(query, [
      email,
      filename,
      analysis.skin_score,
      analysis.face_score,
      analysis.body_score,
      analysis.final_result
    ]);
    
    connection.release();
    console.log(`✅ Analysis saved for ${email}`);
  } catch (err) {
    console.warn(`⚠️ Database save failed: ${err.message}`);
    // Don't throw - app should continue without database
  }
}

/**
 * POST /upload - Main analysis endpoint
 */
app.post('/upload', upload.single('file'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No file provided' });
    }

    const email = req.body.email || req.query.email;
    if (!email) {
      fs.unlinkSync(req.file.path); // Clean up
      return res.status(400).json({ error: 'Email is required' });
    }

    const filePath = req.file.path;
    console.log(`📁 Analyzing file: ${req.file.originalname}`);

    // Run Python detection
    const analysis = await runPythonDetection(filePath);

    if (analysis.error) {
      fs.unlinkSync(filePath);
      return res.status(400).json({ 
        error: analysis.error,
        ...analysis 
      });
    }

    // Save to database (non-blocking)
    await saveToDatabase(email, req.file.originalname, analysis);

    // Clean up uploaded file
    fs.unlinkSync(filePath);

    // Return results
    res.json({
      email,
      file: req.file.originalname,
      ...analysis
    });

  } catch (err) {
    console.error('Analysis error:', err.message);
    
    // Clean up on error
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }

    res.status(500).json({
      error: 'Analysis failed',
      details: err.message,
      skin_score: 0.5,
      face_score: 0.5,
      body_score: 0.5,
      average_score: 0.5,
      final_result: 'ERROR'
    });
  }
});

/**
 * GET /health - Health check endpoint
 */
app.get('/health', (req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

/**
 * GET / - Serve index.html
 */
app.get('/', (req, res) => {
  const indexPath = path.join(__dirname, 'public', 'index.html');
  if (fs.existsSync(indexPath)) {
    res.sendFile(indexPath);
  } else {
    res.json({ message: 'Deepfake Detection API Server', version: '1.0.0' });
  }
});

/**
 * Error handling middleware
 */
app.use((err, req, res, next) => {
  console.error('Unhandled error:', err);
  res.status(500).json({
    error: 'Internal server error',
    message: err.message
  });
});

// Start server
app.listen(PORT, '0.0.0.0', () => {
  console.log(`
╔════════════════════════════════════════╗
║ 🎬 Deepfake Detection Server           ║
║ 🟢 Running on port ${PORT}                 ║
║ 🌐 http://localhost:${PORT}                ║
║ 📊 Upload endpoint: POST /upload        ║
║ 💻 Health check: GET /health            ║
╚════════════════════════════════════════╝
  `);
});

module.exports = app;
