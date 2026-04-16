import React from 'react';
import { BookOpen } from 'lucide-react';

export default function DiseaseLibrary() {
  const diseases = [
    { id: 'bkl', name: 'Benign Keratosis', desc: 'A common non-cancerous skin growth that usually appears on older adults, often looking like a warty or scaly spot.' },
    { id: 'nv', name: 'Melanocytic Nevus', desc: 'Also known as a mole, these are common benign skin lesions caused by a local proliferation of melanocytes.' },
    { id: 'df', name: 'Dermatofibroma', desc: 'A common benign fibrous nodule often found on the lower legs, feeling like a hard lump under the skin.' },
    { id: 'mel', name: 'Melanoma', desc: 'A serious form of skin cancer that begins in cells known as melanocytes. Early detection using models like this is critical.' },
    { id: 'vasc', name: 'Vascular Lesion', desc: 'Includes conditions like cherry angiomas or angiokeratomas; they are characterized by red/purple coloration due to blood vessels.' },
    { id: 'bcc', name: 'Basal Cell Carcinoma', desc: 'The most common type of skin cancer. It rarely spreads but should be treated early to prevent local tissue destruction.' },
    { id: 'akiec', name: 'Actinic Keratosis', desc: 'Precancerous spots caused by sun damage that can potentially develop into squamous cell carcinoma (SCC).' }
  ];

  return (
    <div className="animate-fade-in">
      <div className="flex center gap-1 mb-2">
        <BookOpen size={28} color="var(--accent-primary)" />
        <h1 className="text-xl text-gradient">Disease Reference Library</h1>
      </div>
      
      <p className="text-muted mb-2 text-sm text-center" style={{ maxWidth: '600px', margin: '0 auto 2rem' }}>
        This model classifies lesions into 7 distinct categories. Learn about each condition below to better understand the output predictions.
      </p>

      <div className="results-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))' }}>
        {diseases.map((d, idx) => (
          <div key={d.id} className={`glass-panel delay-${(idx % 4) * 100} animate-fade-in`} style={{ padding: '1.5rem' }}>
            <div className="flex" style={{ justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
               <h3 className="text-lg" style={{ color: 'var(--text-main)' }}>{d.name}</h3>
               <span className="score-badge" style={{ fontSize: '0.8rem', padding: '0.2rem 0.6rem' }}>{d.id.toUpperCase()}</span>
            </div>
            <p className="text-muted text-sm" style={{ lineHeight: '1.6' }}>{d.desc}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
