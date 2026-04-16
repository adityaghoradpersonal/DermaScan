import React from 'react';
import { useNavigate } from 'react-router-dom';
import { ScanLine, ShieldCheck, Database, BrainCircuit, Activity } from 'lucide-react';

export default function Home() {
  const navigate = useNavigate();

  return (
    <div className="home-container animate-fade-in">

      {/* 1. HERO SECTION (Above the Fold) 
          Principle 2.2: Tagline that explicitly conveys what we do.
          Principle 3.1 & 3.2: Most important content above fold, including a specific visual example.
          Principle 4.1: Descriptive link labels.
      */}
      <section className="hero-section flex" style={{ gap: '4rem', alignItems: 'center', marginBottom: '6rem', minHeight: '60vh' }}>

        {/* Left Column: Copy & Actions */}
        <div style={{ flex: '1.2' }}>
          {/* Tagline */}
          <h1 style={{ fontSize: '3.5rem', fontWeight: 800, lineHeight: 1.1, marginBottom: '1.5rem', letterSpacing: '-1px', color: 'var(--text-main)' }}>
            Unsupervised Lesion Localization & Disease Classification.
          </h1>
          <p className="text-muted" style={{ fontSize: '1.25rem', marginBottom: '2.5rem', maxWidth: '600px', lineHeight: 1.6 }}>
            A hybrid deep learning framework combining a Variational Autoencoder (VAE) for mask-free anomaly detection and EfficientNet-B3 for highly accurate multi-class dermatological diagnosis.
          </p>

          {/* Principle 4.1: Clear Descriptive Action */}
          <div className="flex gap-2">
            <button
              className="btn-primary"
              style={{ fontSize: '1.1rem', padding: '1rem 2rem' }}
              onClick={() => navigate('/model')}
            >
              <ScanLine size={20} /> Analyze Dermoscopic Image
            </button>
            <button
              className="btn-secondary"
              style={{ fontSize: '1.1rem', padding: '1rem 2rem' }}
              onClick={() => navigate('/dataset')}
            >
              View HAM10000 Dataset
            </button>
          </div>
        </div>

        {/* Right Column: Visual Example (Principle 3.2) 
            Instead of a generic stock photo, showing a concrete example of the model's heatmap output. 
        */}
        <div style={{ flex: '1' }}>
          <div className="glass-panel" style={{ padding: '2rem', position: 'relative', overflow: 'hidden' }}>
            <div style={{ paddingBottom: '1rem', borderBottom: '2px solid var(--border-dark)', marginBottom: '1.5rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h3 style={{ textTransform: 'uppercase', fontSize: '0.9rem', letterSpacing: '1px' }}>Example Output</h3>
              <span className="score-badge"><ShieldCheck size={16} /> 96% Melanoma</span>
            </div>

            <div className="flex gap-1" style={{ justifyContent: 'space-between' }}>
              <div style={{ flex: 1, textAlign: 'center' }}>
                <div style={{ aspectRatio: '1', backgroundColor: '#e0e0e0', borderRadius: '4px', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <span style={{ fontSize: '0.8rem', color: '#666' }}>Original</span>
                </div>
              </div>
              <div style={{ flex: 1, textAlign: 'center' }}>
                <div style={{ aspectRatio: '1', backgroundColor: '#cce0ff', borderRadius: '4px', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <span style={{ fontSize: '0.8rem', color: '#0056D2' }}>VAE Heatmap</span>
                </div>
              </div>
            </div>

            <p className="text-sm text-muted mt-2">
              The VAE highlights structurally atypical regions as reconstruction errors, acting as a soft segmentation cue for the classifier.
            </p>
          </div>
        </div>
      </section>


      {/* 2. UNIQUE VALUE PROPOSITION (Principle 2.3) 
          Emphasize how it differentiates from competitors (e.g. no masks needed, explainable).
      */}
      <section style={{ marginBottom: '6rem' }}>
        <h2 style={{ fontSize: '2.5rem', marginBottom: '3rem', borderBottom: '4px solid var(--border-dark)', paddingBottom: '1rem', display: 'inline-block' }}>
          What Sets This System Apart
        </h2>

        <div className="features-grid flex" style={{ gap: '2rem' }}>

          <div className="glass-panel flex col gap-1" style={{ flex: 1, padding: '2rem' }}>
            <Activity size={32} color="var(--accent-primary)" style={{ marginBottom: '1rem' }} />
            <h3 style={{ fontSize: '1.5rem', marginBottom: '0.5rem' }}>Unsupervised Localization</h3>
            <p className="text-muted">
              Unlike traditional U-Net pipelines that require highly expensive dense pixel-level annotations, our Variational Autoencoder maps anomalies in an entirely unsupervised manner.
            </p>
          </div>

          <div className="glass-panel flex col gap-1" style={{ flex: 1, padding: '2rem' }}>
            <BrainCircuit size={32} color="var(--accent-primary)" style={{ marginBottom: '1rem' }} />
            <h3 style={{ fontSize: '1.5rem', marginBottom: '0.5rem' }}>97.41% Accuracy</h3>
            <p className="text-muted">
              By combining the VAE's noise-reduction and feature focus with a fine-tuned EfficientNet-B3 classifier, the system achieves state-of-the-art accuracy across all 7 disease categories.
            </p>
          </div>

          <div className="glass-panel flex col gap-1" style={{ flex: 1, padding: '2rem' }}>
            <Database size={32} color="var(--accent-primary)" style={{ marginBottom: '1rem' }} />
            <h3 style={{ fontSize: '1.5rem', marginBottom: '0.5rem' }}>Explainability</h3>
            <p className="text-muted">
              Overcoming the "black-box" nature of CNNs. VAE reconstruction-error heatmaps visually explain the exact failure signals and tissue abnormalities responsible for the diagnosis.
            </p>
          </div>

        </div>
      </section>

      {/* 3. PROJECT DETAILS & TEAM */}
      <section style={{ 
         backgroundColor: 'var(--text-main)', 
         color: 'var(--bg-primary)',
         margin: '0 calc(-50vw + 50%) -8rem calc(-50vw + 50%)',
         padding: '5rem calc(50vw - 50%) 2rem',
         borderTop: '2px solid var(--border-dark)'
       }}>
        <div className="flex" style={{ gap: '4rem', flexWrap: 'wrap' }}>
          <div style={{ flex: 1 }}>
            <h3 style={{ fontSize: '1.5rem', marginBottom: '1rem', color: 'var(--bg-primary)' }}>Vishwakarma Institute of Technology, Pune</h3>
            <p style={{ opacity: 0.8, lineHeight: 1.6, maxWidth: '500px' }}>
              This research project was developed by the Computer Science and Engineering (AI) department to address the growing global health burden of skin cancer by providing a highly accurate, annotation-efficient, and explainable decision support system.
            </p>
          </div>
          <div style={{ flex: 1 }}>
            <h4 style={{ fontSize: '1.1rem', marginBottom: '1rem', color: 'var(--bg-secondary)', textTransform: 'uppercase', letterSpacing: '1px' }}>Research Team</h4>
            <ul style={{ listStyle: 'none', padding: 0, margin: 0, opacity: 0.9, lineHeight: 1.8 }}>
              <li>• Ellie Chougule</li>
              <li>• Miran Jamadar</li>
              <li>• Aditya Ghorad</li>
              <li>• Mukunda Bhalerao</li>
            </ul>
          </div>
        </div>
      </section>

    </div>
  );
}
