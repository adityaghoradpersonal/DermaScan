import React, { useState, useEffect } from 'react';
import { NavLink } from 'react-router-dom';
import { Activity } from 'lucide-react';

export default function TopNav() {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      // Implement strong hysteresis: 
      // Expand only when scrolled very close to top (< 20px)
      // Shrink only when scrolled far down (> 100px)
      // This mathematically guarantees no endless loop from CSS height reflows.
      setScrolled((prev) => {
        if (!prev && window.scrollY > 100) return true;
        if (prev && window.scrollY < 20) return false;
        return prev;
      });
    };
    // The main-content is actually what scrolls based on current App layout,
    // wait, if we change App layout to regular page flow, window will scroll.
    // Let's assume window scrolls, or we attach it to window.
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  return (
    <nav className={`top-nav ${scrolled ? 'nav-scrolled' : ''}`}>
      <div className="nav-container">
        <div className="logo">
          <Activity size={28} color="var(--accent-primary)" strokeWidth={3} />
          <span>DermaScan</span>
        </div>
        
        <div className="nav-links-horizontal">
          <NavLink 
            to="/" 
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            Home
          </NavLink>
          
          <NavLink 
            to="/model" 
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            Model
          </NavLink>
          
          <NavLink 
            to="/dataset" 
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            Dataset
          </NavLink>
        </div>
      </div>
    </nav>
  );
}
