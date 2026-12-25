#!/usr/bin/env python3
import os
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

class AdsorbateAnalyzer:
    """Analyzer for adsorbate structures and bond distances"""
    
    def __init__(self):
        # Define typical bond lengths (in Å)
        self.bond_lengths = {
            'Sn-H': 1.95,     # Sn-H typical bond
            'Sn-O': 2.25,     # Sn-O typical bond
            'O-H': 0.98,      # O-H typical bond
            'H-H': 0.74,      # H-H typical bond
        }
        
        # Bond distance tolerances (±Å)
        self.tolerance = 0.2
        
    def read_poscar(self, filename: str) -> Tuple[List[str], np.ndarray, np.ndarray, List[int]]:
        """Read POSCAR file and return structure data"""
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        # Read scaling factor
        scale = float(lines[1])
        
        # Read lattice vectors
        lattice = np.array([[float(x) for x in line.split()] for line in lines[2:5]]) * scale
        
        # Read atom types and counts
        atom_types = lines[5].split()
        atom_counts = [int(x) for x in lines[6].split()]
        
        # Check format (Direct/Cartesian)
        pos_type = lines[7].strip()[0].upper()
        
        # Read positions
        total_atoms = sum(atom_counts)
        positions = []
        for line in lines[8:8+total_atoms]:
            pos = np.array([float(x) for x in line.split()[:3]])
            positions.append(pos)
        positions = np.array(positions)
        
        # Convert to cartesian if needed
        if pos_type == 'D':
            positions = np.dot(positions, lattice)
            
        return atom_types, lattice, positions, atom_counts
    
    def find_metal_sites(self, 
                        atom_types: List[str], 
                        positions: np.ndarray, 
                        atom_counts: List[int]) -> List[Tuple[int, np.ndarray]]:
        """Find metal (Sn) sites and their indices"""
        metal_sites = []
        current_index = 0
        
        for atype, count in zip(atom_types, atom_counts):
            if atype == 'Sn':
                for i in range(count):
                    site_index = current_index + i
                    metal_sites.append((site_index + 1, positions[site_index]))
            current_index += count
            
        return metal_sites
    
    def calculate_distances(self, 
                          point1: np.ndarray, 
                          point2: np.ndarray) -> float:
        """Calculate distance between two points"""
        return np.linalg.norm(point1 - point2)
    
    def analyze_structure(self, 
                         poscar_file: str) -> Dict:
        """Analyze structure for adsorbates and bond distances"""
        atom_types, lattice, positions, atom_counts = self.read_poscar(poscar_file)
        metal_sites = self.find_metal_sites(atom_types, positions, atom_counts)
        
        # Initialize results
        analysis = {
            'file': poscar_file,
            'metal_sites': len(metal_sites),
            'adsorbates': [],
            'bonds': []
        }
        
        # Track atom indices
        current_idx = 0
        atom_indices = {}
        for atype, count in zip(atom_types, atom_counts):
            atom_indices[atype] = list(range(current_idx, current_idx + count))
            current_idx += count
        
        # Analyze each metal site for nearby adsorbates
        for site_idx, site_pos in metal_sites:
            # Look for H atoms
            if 'H' in atom_types:
                h_positions = positions[atom_indices['H']]
                for h_idx, h_pos in enumerate(h_positions, start=atom_indices['H'][0] + 1):
                    dist = self.calculate_distances(site_pos, h_pos)
                    if abs(dist - self.bond_lengths['Sn-H']) < self.tolerance:
                        analysis['adsorbates'].append({
                            'type': 'H',
                            'metal_site': site_idx,
                            'adsorbate_index': h_idx,
                            'distance': dist
                        })
            
            # Look for O atoms and associated H (water/OH)
            if 'O' in atom_types:
                o_positions = positions[atom_indices['O']]
                for o_idx, o_pos in enumerate(o_positions, start=atom_indices['O'][0] + 1):
                    dist = self.calculate_distances(site_pos, o_pos)
                    if abs(dist - self.bond_lengths['Sn-O']) < self.tolerance:
                        # Check for nearby H atoms to determine if it's water or OH
                        nearby_h = []
                        if 'H' in atom_types:
                            for h_idx, h_pos in enumerate(h_positions, start=atom_indices['H'][0] + 1):
                                h_o_dist = self.calculate_distances(o_pos, h_pos)
                                if abs(h_o_dist - self.bond_lengths['O-H']) < self.tolerance:
                                    nearby_h.append((h_idx, h_o_dist))
                        
                        ads_type = 'OH' if len(nearby_h) == 1 else 'H2O' if len(nearby_h) == 2 else 'O'
                        analysis['adsorbates'].append({
                            'type': ads_type,
                            'metal_site': site_idx,
                            'adsorbate_index': o_idx,
                            'distance': dist,
                            'OH_bonds': nearby_h
                        })
        
        return analysis

def analyze_termination(term_path: str) -> Dict:
    """Analyze all adsorbate structures in a termination directory"""
    analyzer = AdsorbateAnalyzer()
    results = {'termination': os.path.basename(term_path), 'structures': {}}
    
    # Define adsorbate directories to check
    adsorbate_dirs = ['MH', 'MH2O', 'MOH-H']
    
    for ads_dir in adsorbate_dirs:
        poscar_path = os.path.join(term_path, ads_dir, 'POSCAR')
        if os.path.exists(poscar_path):
            try:
                analysis = analyzer.analyze_structure(poscar_path)
                results['structures'][ads_dir] = analysis
            except Exception as e:
                print(f"Error analyzing {poscar_path}: {str(e)}")
    
    return results

def print_analysis_results(results: Dict):
    """Print analysis results in a formatted way"""
    print(f"\nAnalysis Results for {results['termination']}")
    print("=" * 60)
    
    for struct_name, analysis in results['structures'].items():
        print(f"\nStructure: {struct_name}")
        print("-" * 40)
        
        for ads in analysis['adsorbates']:
            print(f"\nAdsorbate Type: {ads['type']}")
            print(f"Metal Site Index: {ads['metal_site']}")
            print(f"Adsorbate Index: {ads['adsorbate_index']}")
            print(f"M-Ads Distance: {ads['distance']:.3f} Å")
            
            if 'OH_bonds' in ads and ads['OH_bonds']:
                print("O-H bonds:")
                for h_idx, dist in ads['OH_bonds']:
                    print(f"  H{h_idx}: {dist:.3f} Å")
        print("-" * 40)

def main():
    """Main execution function"""
    # Define terminations to analyze
    terminations = ['A1_term', 'A2_term', 'I_term', 'Sn_term']
    
    print("Starting adsorbate structure analysis...")
    
    all_results = {}
    for term in terminations:
        if os.path.exists(term):
            print(f"\nAnalyzing termination: {term}")
            results = analyze_termination(term)
            all_results[term] = results
            print_analysis_results(results)
            
            # Save results to file
            output_dir = "adsorbate_analysis"
            os.makedirs(output_dir, exist_ok=True)
            
            with open(os.path.join(output_dir, f"{term}_adsorbates.txt"), 'w') as f:
                f.write(f"Adsorbate Analysis for {term}\n")
                f.write("=" * 60 + "\n\n")
                
                for struct_name, analysis in results['structures'].items():
                    f.write(f"\nStructure: {struct_name}\n")
                    f.write("-" * 40 + "\n")
                    
                    for ads in analysis['adsorbates']:
                        f.write(f"\nAdsorbate Type: {ads['type']}\n")
                        f.write(f"Metal Site Index: {ads['metal_site']}\n")
                        f.write(f"Adsorbate Index: {ads['adsorbate_index']}\n")
                        f.write(f"M-Ads Distance: {ads['distance']:.3f} Å\n")
                        
                        if 'OH_bonds' in ads and ads['OH_bonds']:
                            f.write("O-H bonds:\n")
                            for h_idx, dist in ads['OH_bonds']:
                                f.write(f"  H{h_idx}: {dist:.3f} Å\n")
                        f.write("-" * 40 + "\n")
        else:
            print(f"Warning: {term} directory not found")

if __name__ == "__main__":
    main()