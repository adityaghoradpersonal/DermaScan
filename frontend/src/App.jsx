import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import TopNav from './components/TopNav';
import Home from './pages/Home';
import Model from './pages/Model';
import Dataset from './pages/Dataset';
import ScrollToTop from './components/ScrollToTop';

function App() {
  return (
    <BrowserRouter>
      <ScrollToTop />
      <div className="app-layout">
        <TopNav />
        <main className="page-content">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/model" element={<Model />} />
            <Route path="/dataset" element={<Dataset />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}

export default App;
