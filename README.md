# 🎬 Deepfake Detection System

Advanced AI-powered deepfake detection system using Node.js (Express) backend with Python AI scripts integrated via child_process.

## 🏗️ Architecture

- **Backend**: Node.js + Express.js
- **AI Processing**: Python (standalone scripts)
- **Database**: MySQL
- **Frontend**: HTML5 + JavaScript (Fetch API)
- **Inter-process Communication**: child_process.spawn (Node.js → Python)

## 📋 Prerequisites

- **Node.js** (v14+)
- **Python** (v3.8+)
- **MySQL** (v5.7+)
- **pip** (Python package manager)

## 🚀 Quick Start

### 1. Install Node.js Dependencies

```bash
npm install
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Or install packages individually:

```bash
pip install opencv-python numpy mediapipe deepface
```

### 3. Set Up Database

Create MySQL database:

```sql
CREATE DATABASE IF NOT EXISTS deepfake_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE deepfake_db;

CREATE TABLE IF NOT EXISTS analysis_results (
    id INT AUTO_INCREMENT PRIMARY KEY,
    email VARCHAR(255) NOT NULL,
    input_filename VARCHAR(512),
    skin_score FLOAT NOT NULL,
    face_score FLOAT NOT NULL,
    body_score FLOAT NOT NULL,
    final_status VARCHAR(32) NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

Or use the provided script:

```bash
mysql -u root -p < server/schema.sql
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Update `.env` with your database credentials:

```
PORT=3000
DB_HOST=localhost
DB_USER=deepfake_user
DB_PASSWORD=deepfake_pass
DB_NAME=deepfake_db
```

### 5. Start the Server

```bash
npm start
```

Server will be available at: `http://localhost:3000`

## 📁 Project Structure

```
deepfake-detection/
├── server.js                 # Express server (main entry point)
├── detect.py                 # Standalone Python AI script
├── package.json              # Node.js dependencies
├── .env.example              # Environment template
├── public/                   # Frontend files
│   ├── index.html           # Main HTML
│   ├── script.js            # Frontend JavaScript
│   └── styles.css           # Styling
├── uploads/                  # Temporary upload directory
├── server/                   # Database schema
│   └── schema.sql           # MySQL schema
└── requirements.txt          # Python dependencies
```

## 🔄 Data Flow

```
Frontend (Fetch API)
        ↓
Node.js Server (Express)
        ↓
child_process.spawn (Python)
        ↓
detect.py (AI Analysis)
        ↓
JSON Result
        ↓
MySQL Database (optional)
        ↓
Response to Frontend
```

## 📤 API Endpoints

### POST /upload
Upload media file for analysis

**Request:**
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('email', 'user@example.com');

fetch('http://localhost:3000/upload', {
  method: 'POST',
  body: formData
});
```

**Response:**
```json
{
  "email": "user@example.com",
  "file": "sample.jpg",
  "skin_score": 0.8234,
  "face_score": 0.7512,
  "body_score": 0.6891,
  "skin_result": "Real",
  "face_result": "Real",
  "body_result": "Fake",
  "average_score": 0.7546,
  "final_result": "REAL"
}
```

### GET /health
Health check endpoint

**Response:**
```json
{
  "status": "ok",
  "timestamp": "2024-01-15T10:30:45.123Z"
}
```

## 🧠 AI Analysis Modules

### 1. Skin Texture Analysis (OpenCV)
- Uses Laplacian variance to detect unnatural smoothness
- Applies Local Binary Pattern (LBP) for texture analysis
- Returns score: 0-1 (1 = Real)

### 2. Face Recognition (DeepFace)
- Generates face embeddings using Facenet512
- Analyzes facial landmark consistency
- Detects spoofing artifacts
- Returns score: 0-1 (1 = Real)

### 3. Body Language (MediaPipe)
- Detects body landmarks using MediaPipe Pose
- Analyzes head-shoulder synchronization
- Detects jerky/unnatural movements
- Returns score: 0-1 (1 = Real)

## 📊 Final Verdict

- **Average Score** = (Skin + Face + Body) / 3
- **Result**: 
  - Score > 0.7 = **REAL**
  - Score ≤ 0.7 = **FAKE**

## 🗄️ Database Schema

```sql
CREATE TABLE analysis_results (
    id INT AUTO_INCREMENT PRIMARY KEY,
    email VARCHAR(255) NOT NULL,
    input_filename VARCHAR(512),
    skin_score FLOAT NOT NULL,
    face_score FLOAT NOT NULL,
    body_score FLOAT NOT NULL,
    final_status VARCHAR(32) NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

## 🔧 Advanced Configuration

### Run with Nodemon (Development)

```bash
npm run dev
```

### Custom Python Path

Edit `.env`:
```
PYTHON_PATH=/usr/bin/python3
```

### Custom Port

```bash
PORT=8000 npm start
```

### Database Connection Pooling

Configured in `server.js`:
```javascript
const pool = mysql.createPool({
  host: process.env.DB_HOST,
  user: process.env.DB_USER,
  password: process.env.DB_PASSWORD,
  database: process.env.DB_NAME,
  connectionLimit: 10,
  queueLimit: 0
});
```

## ⚠️ Troubleshooting

### Python script not found
- Ensure `detect.py` is in the same directory as `server.js`
- Check file permissions: `chmod +x detect.py`

### MySQL connection failed
- Verify MySQL is running: `mysql -u root`
- Check `.env` credentials
- Ensure database and table exist

### Port already in use
```bash
# Kill process on port 3000
lsof -ti:3000 | xargs kill -9
# Or use different port
PORT=3001 npm start
```

### Python timeout
- Increase timeout in `server.js`: `timeout: 120000`
- Ensure system has sufficient resources
- Check for hung Python processes

## 📝 File Upload Limits

- **Max File Size**: 100MB
- **Supported Formats**: 
  - Images: JPG, PNG, GIF, BMP, TIFF, WEBP
  - Videos: MP4, MOV, AVI, MKV, WEBM, FLV, WMV

## 🔐 Security Considerations

- File uploads stored temporarily and deleted after analysis
- Validate file types and sizes on both client and server
- Use environment variables for sensitive data
- Implement rate limiting for production
- Use HTTPS in production
- Sanitize user inputs

## 📚 Dependencies

### Node.js
- express: Web framework
- cors: Cross-origin support
- multer: File upload handling
- mysql2: MySQL client
- dotenv: Environment configuration

### Python
- opencv-python: Image/video processing
- numpy: Numerical computing
- mediapipe: Pose/face detection
- deepface: Face recognition
- Fallbacks for missing packages

## 🚢 Production Deployment

1. Use `pm2` for process management:
   ```bash
   npm install -g pm2
   pm2 start server.js --name "deepfake-api"
   ```

2. Use `nginx` as reverse proxy
3. Enable HTTPS with Let's Encrypt
4. Set up logging and monitoring
5. Implement rate limiting
6. Use connection pooling for database

## 📞 Support

For issues or questions, please refer to the API documentation or contact support.

## 📄 License

MIT

---

**Last Updated**: May 2024
