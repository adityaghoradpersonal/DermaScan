import React, { useState, useRef } from 'react';
import axios from 'axios';
import { UploadCloud, ShieldCheck, AlertCircle, RefreshCw, ScanLine, Check } from 'lucide-react';

export const diseaseInfo = {
  nv: {
    fullName: "Melanocytic Nevi",
    description: "Benign neoplasms of melanocytes, commonly known as moles. They are the most common type of skin lesion and are generally harmless, though they can sometimes resemble melanomas."
  },
  mel: {
    fullName: "Melanoma",
    description: "A highly malignant type of skin cancer that develops from melanocytes. It is the most dangerous form of skin cancer, often characterized by irregular borders, uneven colors, and evolving shapes."
  },
  bkl: {
    fullName: "Benign Keratosis",
    description: "A class that includes seborrheic keratoses, solar lentigines, and lichen-planus like keratoses. These are common, non-cancerous skin growths that can appear waxy, scaly, or slightly raised."
  },
  bcc: {
    fullName: "Basal Cell Carcinoma",
    description: "The most common form of skin cancer. It rarely metastasizes but can cause significant local destruction of tissue. Typically presents as slightly transparent bumps or red patches on sun-exposed areas."
  },
  akiec: {
    fullName: "Actinic Keratoses",
    description: "Pre-cancerous scaling lesions caused by sun damage that can progress into squamous cell carcinoma (Bowen's disease)."
  },
  vasc: {
    fullName: "Vascular Lesions",
    description: "Benign skin abnormalities involving blood vessels, such as cherry angiomas, angiokeratomas, and pyogenic granulomas. They usually appear as red or purple nodules."
  },
  df: {
    fullName: "Dermatofibroma",
    description: "Benign, slow-growing skin nodules that often result from a minor injury, like a bug bite. They are typically firm and can vary in color from pink to brown."
  }
};

export default function Scanner() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isScanning, setIsScanning] = useState(false);
  const [scanSuccess, setScanSuccess] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) processFile(selectedFile);
  };

  const processFile = (selectedFile) => {
    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError(null);
    setScanSuccess(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) processFile(droppedFile);
  };

  const startScan = async () => {
    if (!file) return;
    setIsScanning(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await axios.post('http://127.0.0.1:8000/classify/', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      // Fake a slight delay just so the user sees the cool scanning animation
      setTimeout(() => {
        setIsScanning(false);
        setScanSuccess(true);
        // Show checkmark for 1 second before revealing results
        setTimeout(() => {
          setResult(response.data);
        }, 1000);
      }, 1500);

    } catch (err) {
      console.error(err);
      setError("Analysis failed. Ensure the server is running.");
      setIsScanning(false);
      setScanSuccess(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    setScanSuccess(false);
    setIsScanning(false);
  };

  const confidenceScore = result ? parseFloat(result.confidence) : 0;
  const isHighConf = confidenceScore >= 0.7;

  return (
    <div className="animate-fade-in" style={{ animationDelay: '0.1s' }}>
      <h1 className="text-xl mb-1" style={{ color: 'var(--text-main)', letterSpacing: '-1px' }}>AI Lesion Scanner</h1>
      <p className="text-muted mb-2">Upload a dermoscopic image for real-time model inference and anomaly mapping.</p>

      {/* Main Upload / Preview Area */}
      <div className="flex col gap-2">
        {!file ? (
          <div
            className="dropzone delay-100 animate-fade-in"
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
          >
            <input
              type="file"
              className="file-input"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="image/*"
            />
            <div className="center flex col">
              <UploadCloud className="dropzone-icon" />
              <h3 className="text-lg mb-1">Drag & Drop Image Here</h3>
              <p className="text-sm">or click to browse from your computer</p>
            </div>
          </div>
        ) : (
          <div className="glass-panel animate-fade-in" style={{ padding: '2rem' }}>
            <div className="flex" style={{ gap: '2rem', flexWrap: 'wrap' }}>
              {/* Image Preview with overlay scanners */}
              <div className="scanner-container" style={{ flex: '1', minWidth: '200px', maxWidth: '450px' }}>
                <img
                  src={preview}
                  alt="Upload Preview"
                  style={{ width: '100%', maxHeight: '290px', objectFit: 'cover', display: 'block', opacity: isScanning ? 0.7 : 1 }}
                />
                {isScanning && <div className="scanner-beam" />}
              </div>

              <div style={{ flex: '1', display: 'flex', flexDirection: 'column', gap: '1rem', justifyContent: 'center' }}>
                <h3 className="text-lg">Image Ready</h3>
                <p className="text-muted text-sm">{file.name}</p>
                {error && <p style={{ color: 'var(--accent-warning)', fontWeight: 600, marginTop: '0.5rem' }}>{error}</p>}

                <div className="flex gap-1 mt-2" style={{ flexWrap: 'wrap' }}>
                  {isScanning ? (
                    <button disabled className="btn-primary" style={{ backgroundColor: 'white', color: 'var(--accent-primary)', cursor: 'wait' }}>
                      <RefreshCw size={18} className="spin" style={{ animation: 'spin 1s linear infinite' }} /> Processing...
                    </button>
                  ) : scanSuccess ? (
                    <button disabled className="btn-primary" style={{ backgroundColor: 'var(--accent-success)', borderColor: 'var(--border-dark)', color: 'white' }}>
                      <Check size={20} strokeWidth={3} /> Analysis Complete
                    </button>
                  ) : (
                    <button className="btn-primary" onClick={startScan}>
                      <ScanLine size={18} /> Analyze Image
                    </button>
                  )}
                  <button className="btn-secondary" onClick={reset} disabled={isScanning || scanSuccess}>Clear</button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Action Button Area - Shows States based on context */}
        {!file && (
          <div className="flex col gap-1" style={{ alignItems: 'flex-start' }}>
            <button disabled className="btn-secondary" style={{ opacity: 0.5, cursor: 'not-allowed' }}>
              <ScanLine size={18} /> Analyze Image
            </button>
          </div>
        )}
      </div>

      {/* State 3: Results (Staggered Fade In) */}
      {result && (
        <div className="mt-2 delay-200 animate-fade-in">

          <div className="glass-panel mb-2" style={{ padding: '2rem', backgroundColor: 'var(--bg-primary)' }}>
            <p className="text-muted mb-1" style={{ fontWeight: 700 }}>Prediction Result</p>
            
            {/* Top row: Name and Confidence */}
            <div className="flex" style={{ justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.25rem' }}>
               <h2 className="text-xl flex gap-1" style={{ color: 'var(--text-main)', alignItems: 'baseline', margin: 0, lineHeight: 1.2 }}>
                 {diseaseInfo[result.class_name.toLowerCase()]?.fullName || result.class_name.toUpperCase()} 
                 <span style={{ color: 'var(--text-muted)', fontSize: '1.25rem', fontWeight: 500, marginLeft: '0.5rem' }}>({result.class_name.toUpperCase()})</span>
               </h2>
               
               <div className={`score-badge ${isHighConf ? '' : 'warning'}`} style={{ margin: 0, marginTop: '2px' }}>
                 {isHighConf ? <ShieldCheck size={20} /> : <AlertCircle size={20} />}
                 {(confidenceScore * 100).toFixed(2)}% Confidence
               </div>
            </div>
            
            {/* Meta Data */}
            <p className="text-sm text-muted mb-2" style={{ fontWeight: 600 }}>Class ID: {result.class_id}</p>
            
            {/* Description */}
            <p className="text-main" style={{ lineHeight: 1.6, borderTop: '2px solid var(--border-dark)', paddingTop: '1.5rem', marginTop: '1.5rem' }}>
               {diseaseInfo[result.class_name.toLowerCase()]?.description || "No detailed description available for this class."}
            </p>
          </div>

          <div className="results-grid">
            <div className="glass-panel result-card delay-100 animate-fade-in">
              <h3 style={{ textTransform: 'uppercase', letterSpacing: '-0.5px' }}>Original Input</h3>
              <img src={`data:image/png;base64,${result.original_image_base64}`} alt="Original" />
            </div>

            <div className="glass-panel result-card delay-200 animate-fade-in">
              <h3 style={{ textTransform: 'uppercase', letterSpacing: '-0.5px' }}>Reconstructed Image</h3>
              <img src={`data:image/png;base64,${result.reconstruction_base64}`} alt="Reconstruction" />
            </div>

            <div className="glass-panel result-card delay-300 animate-fade-in">
              <h3 style={{ textTransform: 'uppercase', letterSpacing: '-0.5px' }}>Anomaly Heatmap</h3>
              <img src={`data:image/png;base64,${result.softmask_base64}`} alt="Softmask" />
            </div>
          </div>

          <div className="flex center mt-2">
            <button className="btn-secondary" onClick={reset} style={{ marginTop: '20px' }}>
              <RefreshCw size={16} /> Scan Another Image
            </button>
          </div>
        </div>
      )}

      {/* CSS for spinner if not in index.css */}
      <style>{`
        @keyframes spin { 100% { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
}
