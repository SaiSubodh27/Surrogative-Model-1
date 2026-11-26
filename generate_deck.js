const pptxgen = require('pptxgenjs');
const path = require('path');

const pres = new pptxgen();
pres.layout = 'LAYOUT_16x9'; // 10" x 5.625"
pres.author = 'IonCast Research Team';
pres.title = 'IonCast: Physics-Informed Surrogate Modeling for Solid-State Batteries';

// Color Palette Definition (Hex without #)
const PRIMARY = 'EE5622';       // User's primary orange
const PRIMARY_LIGHT = 'FFF5F0'; // Soft warm orange background
const PRIMARY_MUTED = 'FED7D2'; // Soft border accent
const BG_LIGHT = 'FFFFFF';      // Pure white
const CARD_BG = 'F8F9FA';       // Soft light grey card background
const CARD_BORDER = 'E2E8F0';   // Light grey border
const TEXT_DARK = '1A1A1A';     // Primary dark text
const TEXT_MUTED = '64748B';    // Secondary slate text
const TEXT_BODY = '334155';     // Body text
const ACCENT_GREEN = '10B981';  // Success accent
const ACCENT_BLUE = '0284C7';   // Secondary info accent

const LOGO_PATH = path.join(__dirname, 'slides_assets', 'logo.png');
const BVSE_IMG = path.join(__dirname, 'slides_assets', 'bvse_landscape.jpg');
const PELLET_IMG = path.join(__dirname, 'slides_assets', 'pellet_gap.jpg');
const GUI_IMG = path.join(__dirname, 'slides_assets', 'gui_demo.png');

// Helper to add standard header on content slides
function addSlideHeader(slide, category, title) {
    // Header category pill text
    slide.addText(category.toUpperCase(), {
        x: 0.8,
        y: 0.4,
        w: 7.0,
        h: 0.25,
        fontSize: 10,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    // Main slide title
    slide.addText(title, {
        x: 0.8,
        y: 0.65,
        w: 7.8,
        h: 0.55,
        fontSize: 22,
        bold: true,
        color: TEXT_DARK,
        fontFace: 'Cambria',
        margin: 0
    });

    // Logo on top right
    slide.addImage({
        path: LOGO_PATH,
        x: 8.7,
        y: 0.4,
        w: 0.55,
        h: 0.55
    });
}

// ==========================================
// SLIDE 1: Title Slide (Cover)
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };

    // Decorative subtle card on right/center
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 0.8,
        w: 8.4,
        h: 4.0,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    // Logo
    slide.addImage({
        path: LOGO_PATH,
        x: 1.2,
        y: 1.1,
        w: 0.9,
        h: 0.9
    });

    // Title & Subtitle
    slide.addText('IonCast', {
        x: 2.25,
        y: 1.15,
        w: 6.5,
        h: 0.6,
        fontSize: 34,
        bold: true,
        color: PRIMARY,
        fontFace: 'Cambria',
        margin: 0
    });

    slide.addText('Physics-Informed Surrogate Modeling for Ultrafast Solid-State Battery Screening', {
        x: 1.2,
        y: 2.05,
        w: 7.6,
        h: 0.6,
        fontSize: 15,
        bold: true,
        color: TEXT_DARK,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('Bridging the single-crystal DFT/BVSE theory to laboratory experimental pellet conductivity with sub-10ms inference.', {
        x: 1.2,
        y: 2.7,
        w: 7.6,
        h: 0.5,
        fontSize: 12,
        color: TEXT_MUTED,
        fontFace: 'Arial',
        margin: 0
    });

    // 3 Highlight Stats along bottom
    const stats = [
        { label: 'Inference Speed', val: '< 10 ms', desc: '250,000x faster than BVSE' },
        { label: 'Physics Descriptors', val: '343 Features', desc: 'Magpie + Geometry + Topology' },
        { label: 'Lab Error Slashed', val: '81.6% Drop', desc: 'v6 Obliex Domain Corrector' }
    ];

    stats.forEach((s, idx) => {
        const sx = 1.2 + idx * 2.55;
        slide.addShape(pres.ShapeType.rect, {
            x: sx,
            y: 3.35,
            w: 2.45,
            h: 1.2,
            fill: { color: BG_LIGHT },
            line: { color: PRIMARY_MUTED, width: 1 }
        });

        slide.addText(s.val, {
            x: sx + 0.15,
            y: 3.45,
            w: 2.15,
            h: 0.35,
            fontSize: 16,
            bold: true,
            color: PRIMARY,
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(s.label, {
            x: sx + 0.15,
            y: 3.82,
            w: 2.15,
            h: 0.25,
            fontSize: 11,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(s.desc, {
            x: sx + 0.15,
            y: 4.07,
            w: 2.15,
            h: 0.35,
            fontSize: 9.5,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 2: The Bottleneck in Battery Discovery
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Problem Statement', 'The Computational Bottleneck in Solid Electrolyte Discovery');

    // Left Card: Traditional Approach (Red/Grey)
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 1.4,
        w: 4.05,
        h: 3.7,
        fill: { color: CARD_BG },
        line: { color: CARD_BORDER, width: 1 }
    });

    slide.addText('Traditional Simulations (DFT / BVSE)', {
        x: 1.05,
        y: 1.6,
        w: 3.55,
        h: 0.4,
        fontSize: 15,
        bold: true,
        color: TEXT_DARK,
        fontFace: 'Arial',
        margin: 0
    });

    const dftItems = [
        { title: 'Extreme Computational Latency', desc: 'Takes 30 to 120 minutes per crystal structure.' },
        { title: 'Screening Impasse', desc: 'Cannot screen candidate libraries of 100,000+ compounds.' },
        { title: 'Rigid Single-Crystal Idealization', desc: 'Ignores grain boundaries, voids, and thermal lattice expansion.' },
        { title: 'Massive Prediction Gap', desc: 'Overestimates real battery pellet conductivity by 2–4 orders of magnitude.' }
    ];

    dftItems.forEach((item, idx) => {
        const iy = 2.1 + idx * 0.72;
        slide.addText(`• ${item.title}:`, {
            x: 1.05,
            y: iy,
            w: 3.55,
            h: 0.25,
            fontSize: 11.5,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(item.desc, {
            x: 1.2,
            y: iy + 0.22,
            w: 3.4,
            h: 0.4,
            fontSize: 10.5,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });

    // Right Card: IonCast AI Solution (Orange accent)
    slide.addShape(pres.ShapeType.rect, {
        x: 5.15,
        y: 1.4,
        w: 4.05,
        h: 3.7,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1.5 }
    });

    slide.addText('The IonCast AI Paradigm', {
        x: 5.4,
        y: 1.6,
        w: 3.55,
        h: 0.4,
        fontSize: 15,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    const aiItems = [
        { title: 'Sub-10ms Inference Speed', desc: 'Evaluates entire crystal structures in under 0.01 seconds (>250,000x speedup).' },
        { title: 'High-Throughput Materials Screening', desc: 'Capable of scanning 100,000+ materials in minutes.' },
        { title: '343 Physics-Informed Descriptors', desc: 'Explicitly maps chemical trap depth, doorway radii, and polarizability.' },
        { title: 'Domain-Adaptive Lab Accuracy', desc: 'v6 Obliex corrector aligns single-crystal physics with real sintered pellets.' }
    ];

    aiItems.forEach((item, idx) => {
        const iy = 2.1 + idx * 0.72;
        slide.addText(`✔ ${item.title}:`, {
            x: 5.4,
            y: iy,
            w: 3.55,
            h: 0.25,
            fontSize: 11.5,
            bold: true,
            color: PRIMARY,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(item.desc, {
            x: 5.55,
            y: iy + 0.22,
            w: 3.4,
            h: 0.4,
            fontSize: 10.5,
            color: TEXT_BODY,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 3: What is BVSE?
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Theoretical Baseline', 'What is BVSE (Bond Valence Site Energy)?');

    // Left Column: Method description
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 1.4,
        w: 3.9,
        h: 3.7,
        fill: { color: CARD_BG },
        line: { color: CARD_BORDER, width: 1 }
    });

    slide.addText('Electrostatic & Morse Energy Grid', {
        x: 1.05,
        y: 1.6,
        w: 3.4,
        h: 0.35,
        fontSize: 14,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('BVSE discretizes a crystal unit cell into a 3D grid of millions of tiny voxels (0.1 Å resolution) and calculates the insertion energy cost for Li+:', {
        x: 1.05,
        y: 2.0,
        w: 3.4,
        h: 0.7,
        fontSize: 11,
        color: TEXT_BODY,
        fontFace: 'Arial',
        margin: 0
    });

    // Formula Box
    slide.addShape(pres.ShapeType.rect, {
        x: 1.05,
        y: 2.75,
        w: 3.4,
        h: 0.65,
        fill: { color: BG_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    slide.addText('ΔE(r) = E_Morse(r) + E_Coulomb(r)', {
        x: 1.15,
        y: 2.88,
        w: 3.2,
        h: 0.4,
        fontSize: 13,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        align: 'center',
        margin: 0
    });

    slide.addText('3D Percolation Flood-Fill:\nA graph search identifies the lowest continuous threshold energy (Ea) that connects opposing unit cell boundaries.', {
        x: 1.05,
        y: 3.55,
        w: 3.4,
        h: 1.3,
        fontSize: 11,
        color: TEXT_BODY,
        fontFace: 'Arial',
        margin: 0
    });

    // Right Column: Image with exact 16:9 ratio
    slide.addImage({
        path: BVSE_IMG,
        x: 4.9,
        y: 1.55,
        w: 4.3,
        h: 2.4, // 16:9 aspect ratio preserved (4.3 / 1.777 = 2.41)
    });

    // Image Caption Card
    slide.addShape(pres.ShapeType.rect, {
        x: 4.9,
        y: 4.1,
        w: 4.3,
        h: 1.0,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    slide.addText('3D BVSE Energy Landscape & Percolation', {
        x: 5.05,
        y: 4.2,
        w: 4.0,
        h: 0.25,
        fontSize: 11,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('Showing low-energy blue channels (Li+ percolation corridors) vs high-energy red barriers within the crystal framework.', {
        x: 5.05,
        y: 4.48,
        w: 4.0,
        h: 0.5,
        fontSize: 9.5,
        color: TEXT_MUTED,
        fontFace: 'Arial',
        margin: 0
    });
}

// ==========================================
// SLIDE 4: Why BVSE Fails (4 Drawbacks)
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Physical Limitations', 'Why Traditional BVSE Fails for Real Batteries');

    const drawbacks = [
        {
            num: '01',
            title: 'Rigid Lattice Assumption',
            desc: 'Surrounding atoms are treated as frozen, immovable spheres. Ignores dynamic lattice vibrations (phonons) and local framework expansion during ion hops.'
        },
        {
            num: '02',
            title: 'Single Crystal Idealization',
            desc: 'Simulates a 100% defect-free infinite single crystal. Completely blind to grain boundaries, micro-cracks, and pore tortuosity, overestimating conductivity by 2–4 orders of magnitude.'
        },
        {
            num: '03',
            title: 'Static Formal Oxidation States',
            desc: 'Assumes pure ionic point charges (Li+, O2-, S2-). Fails to capture covalent bond softening and polarizable anion deformation in Argyrodites and Halides.'
        },
        {
            num: '04',
            title: 'High Computational Latency',
            desc: 'Evaluating millions of voxels takes 30 to 120 minutes per compound. Unusable for modern high-throughput materials screening campaigns.'
        }
    ];

    drawbacks.forEach((d, idx) => {
        const col = idx % 2;
        const row = Math.floor(idx / 2);
        const x = 0.8 + col * 4.3;
        const y = 1.4 + row * 1.9;

        slide.addShape(pres.ShapeType.rect, {
            x: x,
            y: y,
            w: 4.1,
            h: 1.75,
            fill: { color: CARD_BG },
            line: { color: CARD_BORDER, width: 1 }
        });

        // Number Badge
        slide.addShape(pres.ShapeType.rect, {
            x: x + 0.2,
            y: y + 0.2,
            w: 0.5,
            h: 0.35,
            fill: { color: PRIMARY_LIGHT },
            line: { color: PRIMARY_MUTED, width: 1 }
        });

        slide.addText(d.num, {
            x: x + 0.2,
            y: y + 0.24,
            w: 0.5,
            h: 0.3,
            fontSize: 11,
            bold: true,
            color: PRIMARY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(d.title, {
            x: x + 0.8,
            y: y + 0.22,
            w: 3.1,
            h: 0.35,
            fontSize: 13,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(d.desc, {
            x: x + 0.2,
            y: y + 0.65,
            w: 3.7,
            h: 0.95,
            fontSize: 10.5,
            color: TEXT_BODY,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 5: IonCast Architecture: 5-Stage Pipeline
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'System Architecture', 'IonCast: 5-Stage Physics-Informed ML Architecture');

    const stages = [
        {
            num: 'STAGE 1',
            name: 'Structure Parsing',
            tech: 'Pymatgen / CIF Parser',
            points: ['CIF Atomic Coordinates', 'Space Group Symmetry', 'Stoichiometric Formula']
        },
        {
            num: 'STAGE 2',
            name: 'Feature Engine',
            tech: '343 Physics Descriptors',
            points: ['145 Magpie Compositional', '120 CIF Geometric Features', '78 Electrostatic Descriptors']
        },
        {
            num: 'STAGE 3',
            name: 'Base Ensemble',
            tech: '5 Diverse ML Models',
            points: ['LightGBM (Leaf-wise)', 'XGBoost (Exact splits)', 'CatBoost, HGB & ExtraTrees']
        },
        {
            num: 'STAGE 4',
            name: 'Stacking Meta-Learner',
            tech: 'Ridge / Out-of-Fold CV',
            points: ['R² = 0.8128 (Holdout)', 'MAE = 0.187 eV', 'Outputs: Activation Ea (eV)']
        },
        {
            num: 'STAGE 5',
            name: 'Physics & Obliex',
            tech: 'Arrhenius + v6 Corrector',
            points: ['σ(T) Arrhenius mapping', '81-feature residual shift', 'Outputs: Lab-accurate σ']
        }
    ];

    stages.forEach((st, idx) => {
        const x = 0.8 + idx * 1.72;
        const y = 1.4;

        slide.addShape(pres.ShapeType.rect, {
            x: x,
            y: y,
            w: 1.6,
            h: 3.7,
            fill: { color: idx === 4 ? PRIMARY_LIGHT : CARD_BG },
            line: { color: idx === 4 ? PRIMARY : CARD_BORDER, width: idx === 4 ? 1.5 : 1 }
        });

        slide.addText(st.num, {
            x: x + 0.1,
            y: y + 0.15,
            w: 1.4,
            h: 0.25,
            fontSize: 9,
            bold: true,
            color: PRIMARY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(st.name, {
            x: x + 0.05,
            y: y + 0.45,
            w: 1.5,
            h: 0.5,
            fontSize: 12,
            bold: true,
            color: TEXT_DARK,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(st.tech, {
            x: x + 0.05,
            y: y + 1.0,
            w: 1.5,
            h: 0.35,
            fontSize: 9,
            bold: true,
            color: TEXT_MUTED,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        // Bullet points
        st.points.forEach((pt, pidx) => {
            const py = y + 1.5 + pidx * 0.65;
            slide.addText(`• ${pt}`, {
                x: x + 0.1,
                y: py,
                w: 1.4,
                h: 0.55,
                fontSize: 9.5,
                color: TEXT_BODY,
                fontFace: 'Arial',
                margin: 0
            });
        });
    });
}

// ==========================================
// SLIDE 6: Feature Engineering Engine (343 Descriptors)
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Descriptor Engineering', '343 Physics-Informed Numerical Descriptors');

    const featureGroups = [
        {
            title: 'Compositional Physics',
            count: '145 Features',
            tool: 'Matminer Magpie Featurizer',
            desc: 'Statistical distributions (mean, std dev, range, min, max) across chemical properties:',
            bullets: [
                'Electronegativity difference (Coulombic trap depth)',
                'Atomic & covalent radii of framework atoms',
                'Unfilled f- and d-orbitals (Rare Earth tracking)',
                'Molar volume, valence electron configuration'
            ]
        },
        {
            title: 'Lattice & Pore Geometry',
            count: '120 Features',
            tool: 'Pymatgen Structure Engine',
            desc: 'Direct crystallographic descriptors extracted from 3D unit cell geometry:',
            bullets: [
                'Voronoi bottleneck doorway radius (Å)',
                'Unit cell density & packing fraction',
                'Lattice parameters (a, b, c, α, β, γ)',
                'Coordination numbers & cage polyhedron volumes'
            ]
        },
        {
            title: 'Electrostatic & Topology',
            count: '78 Features',
            tool: 'Coulomb & Graph Analyzers',
            desc: 'Sublattice connectivity and ionic framework charge dynamics:',
            bullets: [
                'Coulomb matrix eigenvalues & charge distribution',
                'Li-sublattice connectivity & percolation dimension',
                'Anion polarizability & lattice softness index',
                'Framework formal charge density'
            ]
        }
    ];

    featureGroups.forEach((fg, idx) => {
        const x = 0.8 + idx * 2.85;
        slide.addShape(pres.ShapeType.rect, {
            x: x,
            y: 1.4,
            w: 2.7,
            h: 3.7,
            fill: { color: CARD_BG },
            line: { color: CARD_BORDER, width: 1 }
        });

        slide.addText(fg.count, {
            x: x + 0.15,
            y: 1.55,
            w: 2.4,
            h: 0.25,
            fontSize: 10,
            bold: true,
            color: PRIMARY,
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(fg.title, {
            x: x + 0.15,
            y: 1.82,
            w: 2.4,
            h: 0.35,
            fontSize: 14,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(fg.desc, {
            x: x + 0.15,
            y: 2.25,
            w: 2.4,
            h: 0.55,
            fontSize: 10,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });

        fg.bullets.forEach((b, bidx) => {
            const by = 2.9 + bidx * 0.52;
            slide.addText(`✔ ${b}`, {
                x: x + 0.15,
                y: by,
                w: 2.4,
                h: 0.48,
                fontSize: 9.5,
                color: TEXT_BODY,
                fontFace: 'Arial',
                margin: 0
            });
        });
    });
}

// ==========================================
// SLIDE 7: What Drives Ionic Conductivity? (Feature Importance %)
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'SHAP & Model Interpretability', 'What Drives Ionic Conductivity? (Feature Importance %)');

    const topFeatures = [
        { rank: '1', name: 'Lattice Density & Free Volume', pct: '18.4%', desc: 'Open framework space allowing unhindered Li+ transport.' },
        { rank: '2', name: 'Electronegativity Difference (Δχ)', pct: '14.2%', desc: 'Weaker Coulombic binding lowers the activation energy barrier.' },
        { rank: '3', name: 'Voronoi Bottleneck Aperture Radius', pct: '13.8%', desc: 'Doorway size (>2.5 Å) between coordination cages.' },
        { rank: '4', name: 'Anion Polarizability & Softness', pct: '11.6%', desc: 'Soft anions (S2-, I-, Br-) deform easily around migrating Li+.' },
        { rank: '5', name: 'Heavy Cation Radii (La3+, Y3+, Zr4+)', pct: '9.5%', desc: 'Large scaffolding atoms prop open 3D conduction tunnels.' },
        { rank: '6', name: 'Li+ Carrier Concentration & Vacancy', pct: '8.7%', desc: 'Optimal ratio of mobile Li+ ions to empty hopping sites.' }
    ];

    topFeatures.forEach((tf, idx) => {
        const col = idx % 2;
        const row = Math.floor(idx / 2);
        const x = 0.8 + col * 4.3;
        const y = 1.4 + row * 1.25;

        slide.addShape(pres.ShapeType.rect, {
            x: x,
            y: y,
            w: 4.1,
            h: 1.12,
            fill: { color: CARD_BG },
            line: { color: CARD_BORDER, width: 1 }
        });

        // Percentage Badge
        slide.addShape(pres.ShapeType.rect, {
            x: x + 0.15,
            y: y + 0.2,
            w: 0.85,
            h: 0.72,
            fill: { color: PRIMARY_LIGHT },
            line: { color: PRIMARY_MUTED, width: 1 }
        });

        slide.addText(tf.pct, {
            x: x + 0.15,
            y: y + 0.35,
            w: 0.85,
            h: 0.4,
            fontSize: 13,
            bold: true,
            color: PRIMARY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(tf.name, {
            x: x + 1.12,
            y: y + 0.2,
            w: 2.85,
            h: 0.35,
            fontSize: 12,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(tf.desc, {
            x: x + 1.12,
            y: y + 0.55,
            w: 2.85,
            h: 0.48,
            fontSize: 10,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 8: The Single-Crystal vs Pellet Reality Gap
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Experimental Reality', 'The Single-Crystal vs Experimental Pellet Gap');

    // Left Column: Physical Explanation
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 1.4,
        w: 3.9,
        h: 3.7,
        fill: { color: CARD_BG },
        line: { color: CARD_BORDER, width: 1 }
    });

    slide.addText('Why Base Predictions Differ From Lab Pellets', {
        x: 1.05,
        y: 1.6,
        w: 3.4,
        h: 0.45,
        fontSize: 13,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    const gapPoints = [
        { title: 'Single Crystal (DFT / Base ML)', desc: 'Models ideal, defect-free bulk crystal lattices (intrinsic conductivity σ_bulk).' },
        { title: 'Polycrystalline Pellet (Lab Reality)', desc: 'Sintered battery electrolyte pellets contain grain boundaries (R_gb), pores, and surface oxidation.' },
        { title: 'Total Resistance Equation', desc: 'R_total = R_bulk + R_gb. In oxides, grain boundary resistance often dominates bulk resistance by 10x to 100x.' }
    ];

    gapPoints.forEach((gp, idx) => {
        const gy = 2.15 + idx * 0.9;
        slide.addText(`• ${gp.title}:`, {
            x: 1.05,
            y: gy,
            w: 3.4,
            h: 0.25,
            fontSize: 11,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(gp.desc, {
            x: 1.2,
            y: gy + 0.22,
            w: 3.25,
            h: 0.6,
            fontSize: 10,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });

    // Right Column: Image with exact 16:9 ratio
    slide.addImage({
        path: PELLET_IMG,
        x: 4.9,
        y: 1.55,
        w: 4.3,
        h: 2.4, // 16:9 aspect ratio
    });

    // Caption Card
    slide.addShape(pres.ShapeType.rect, {
        x: 4.9,
        y: 4.1,
        w: 4.3,
        h: 1.0,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    slide.addText('Bridging Single-Crystal Theory to Real Lab Pellets', {
        x: 5.05,
        y: 4.2,
        w: 4.0,
        h: 0.25,
        fontSize: 11,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('IonCast’s v6 Obliex Corrector accounts for grain boundary tortuosity and sintering quality to predict real experimental conductivity.', {
        x: 5.05,
        y: 4.48,
        w: 4.0,
        h: 0.5,
        fontSize: 9.5,
        color: TEXT_MUTED,
        fontFace: 'Arial',
        margin: 0
    });
}

// ==========================================
// SLIDE 9: v6 Obliex Corrector: Domain Adaptation
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Physics Correction', 'v6 Obliex Corrector: 81.6% Error Reduction');

    // Left Stat Card
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 1.4,
        w: 3.9,
        h: 3.7,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY, width: 1.5 }
    });

    slide.addText('81.6% ERROR REDUCTION', {
        x: 1.05,
        y: 1.65,
        w: 3.4,
        h: 0.35,
        fontSize: 14,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('Residual Physics Formulation:', {
        x: 1.05,
        y: 2.05,
        w: 3.4,
        h: 0.25,
        fontSize: 11,
        color: TEXT_MUTED,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addShape(pres.ShapeType.rect, {
        x: 1.05,
        y: 2.35,
        w: 3.4,
        h: 0.65,
        fill: { color: BG_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    slide.addText('log₁₀(σ_corrected) = log₁₀(σ_base) + Δ_Obliex', {
        x: 1.15,
        y: 2.5,
        w: 3.2,
        h: 0.35,
        fontSize: 11.5,
        bold: true,
        color: PRIMARY,
        align: 'center',
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('Benchmark Across 292 Lab Materials:', {
        x: 1.05,
        y: 3.15,
        w: 3.4,
        h: 0.25,
        fontSize: 11,
        bold: true,
        color: TEXT_DARK,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('• Base Model Log Error: 2.63 orders of magnitude\n• Obliex Corrected Log Error: 0.48 orders of mag\n• Accuracy: Matches experimental EIS margins.', {
        x: 1.05,
        y: 3.45,
        w: 3.4,
        h: 1.4,
        fontSize: 10.5,
        color: TEXT_BODY,
        fontFace: 'Arial',
        margin: 0
    });

    // Right Column: Top Obliex Features
    slide.addShape(pres.ShapeType.rect, {
        x: 4.9,
        y: 1.4,
        w: 4.3,
        h: 3.7,
        fill: { color: CARD_BG },
        line: { color: CARD_BORDER, width: 1 }
    });

    slide.addText('Top Obliex Corrector Descriptors (81 Features)', {
        x: 5.15,
        y: 1.65,
        w: 3.8,
        h: 0.35,
        fontSize: 13,
        bold: true,
        color: TEXT_DARK,
        fontFace: 'Arial',
        margin: 0
    });

    const obliexFeats = [
        { name: 'Stoichiometric Complexity (Norms 0–10)', share: '28%', desc: 'Measures structural disorder and vacancy dynamics at grain boundaries.' },
        { name: 'Mendeleev & Periodic Group Numbers', share: '24%', desc: 'Differentiates hard oxide interfaces (high R_gb) from soft sulfides/halides.' },
        { name: 'Base Model Bulk Anchor log₁₀(σ_base)', share: '22%', desc: 'Physical baseline ensuring the correction scales with intrinsic hopping.' },
        { name: 'Anion Electronegativity & Polarizability Range', share: '14%', desc: 'Quantifies grain-to-grain contact impedance and charge transfer.' },
        { name: 'Atomic Number Ranges & Mass Spread', share: '12%', desc: 'Tracks heavy framework atom density and lattice stiffness.' }
    ];

    obliexFeats.forEach((of, idx) => {
        const oy = 2.05 + idx * 0.58;
        slide.addText(`• ${of.name} (${of.share}):`, {
            x: 5.15,
            y: oy,
            w: 3.8,
            h: 0.22,
            fontSize: 10.5,
            bold: true,
            color: PRIMARY,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(of.desc, {
            x: 5.3,
            y: oy + 0.2,
            w: 3.65,
            h: 0.35,
            fontSize: 9.5,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 10: Lithium Solid Electrolyte Family Coverage
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Material Diversity', 'Comprehensive Coverage: 5 Lithium Electrolyte Families');

    const families = [
        {
            name: 'Garnet Oxides',
            ex: 'Li7La3Zr2O12 (LLZO)',
            sigma: '1.25 mS/cm',
            trait: 'Excellent stability against Li metal anode (0–3.0 V). Bulky La3+ opens wide 3D hopping channels.'
        },
        {
            name: 'Thiophosphates / Sulfides',
            ex: 'Li6PS5Cl (Argyrodite)',
            sigma: '3.85 mS/cm',
            trait: 'Highest room-temperature conductivity (>10 mS/cm in LGPS). Soft, deformable polarizable lattice.'
        },
        {
            name: 'Halides',
            ex: 'Li3YCl6 / Li3InCl6',
            sigma: '0.88 mS/cm',
            trait: 'High oxidation voltage stability (>4.0 V vs Li/Li+). Ideal for pairing directly with high-voltage cathodes.'
        },
        {
            name: 'NASICON Phosphates',
            ex: 'Li1.3Al0.3Ti1.7(PO4)3 (LATP)',
            sigma: '0.71 mS/cm',
            trait: 'Rigid 3D covalent framework with high electrochemical stability and moisture tolerance in ambient air.'
        },
        {
            name: 'Perovskites & Anti-Perovskites',
            ex: 'Li0.33La0.56TiO3 (LLTO)',
            sigma: '0.68 mS/cm',
            trait: 'High bulk conductivity driven by A-site vacancy hopping. Anti-perovskites (Li3OCl) enable low melting points.'
        }
    ];

    families.forEach((fam, idx) => {
        const x = 0.8 + idx * 1.72;
        const y = 1.4;

        slide.addShape(pres.ShapeType.rect, {
            x: x,
            y: y,
            w: 1.6,
            h: 3.7,
            fill: { color: CARD_BG },
            line: { color: CARD_BORDER, width: 1 }
        });

        slide.addText(fam.name, {
            x: x + 0.08,
            y: y + 0.18,
            w: 1.44,
            h: 0.5,
            fontSize: 12,
            bold: true,
            color: PRIMARY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(fam.ex, {
            x: x + 0.08,
            y: y + 0.72,
            w: 1.44,
            h: 0.45,
            fontSize: 10,
            bold: true,
            color: TEXT_DARK,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        // Pill for conductivity
        slide.addShape(pres.ShapeType.rect, {
            x: x + 0.15,
            y: y + 1.25,
            w: 1.3,
            h: 0.35,
            fill: { color: PRIMARY_LIGHT },
            line: { color: PRIMARY_MUTED, width: 1 }
        });

        slide.addText(`σ: ${fam.sigma}`, {
            x: x + 0.15,
            y: y + 1.32,
            w: 1.3,
            h: 0.25,
            fontSize: 9.5,
            bold: true,
            color: PRIMARY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(fam.trait, {
            x: x + 0.1,
            y: y + 1.75,
            w: 1.4,
            h: 1.8,
            fontSize: 9.5,
            color: TEXT_BODY,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 11: Benchmark Across 5 Families: Speed & Accuracy
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Validation Benchmark', '5-Family Benchmark: BVSE vs Base vs Obliex vs Experiment');

    // Table of Results
    const tableData = [
        [
            { text: 'Family', options: { bold: true, color: 'FFFFFF', fill: { color: 'EE5622' } } },
            { text: 'Material', options: { bold: true, color: 'FFFFFF', fill: { color: 'EE5622' } } },
            { text: 'BVSE Theoretical', options: { bold: true, color: 'FFFFFF', fill: { color: 'EE5622' } } },
            { text: 'Base IonCast', options: { bold: true, color: 'FFFFFF', fill: { color: 'EE5622' } } },
            { text: 'Obliex Corrected', options: { bold: true, color: 'FFFFFF', fill: { color: 'EE5622' } } },
            { text: 'Lab Ground Truth', options: { bold: true, color: 'FFFFFF', fill: { color: 'EE5622' } } }
        ],
        ['Garnet Oxide', 'Li7La3Zr2O12 (LLZO)', '12.4 mS/cm', '11.8 mS/cm', '1.15 mS/cm', '1.0 – 1.3 mS/cm'],
        ['Thiophosphate', 'Li6PS5Cl (Argyrodite)', '18.5 mS/cm', '16.2 mS/cm', '3.85 mS/cm', '2.5 – 4.0 mS/cm'],
        ['Halide', 'Li3YCl6 (Yttrium Halide)', '4.20 mS/cm', '3.90 mS/cm', '0.82 mS/cm', '0.7 – 1.0 mS/cm'],
        ['NASICON', 'Li1.3Al0.3Ti1.7(PO4)3', '8.60 mS/cm', '7.90 mS/cm', '0.71 mS/cm', '0.5 – 0.9 mS/cm'],
        ['Perovskite', 'Li0.33La0.56TiO3 (LLTO)', '9.10 mS/cm', '8.40 mS/cm', '0.68 mS/cm', '0.5 – 0.8 mS/cm']
    ];

    slide.addTable(tableData, {
        x: 0.8,
        y: 1.4,
        w: 8.4,
        h: 2.2,
        fontSize: 10,
        fontFace: 'Arial',
        align: 'center',
        valign: 'middle',
        rowH: [0.4, 0.35, 0.35, 0.35, 0.35, 0.35],
        border: { color: CARD_BORDER, width: 1 }
    });

    // Bottom Speed Comparison Banner
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 3.85,
        w: 8.4,
        h: 1.25,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY, width: 1.5 }
    });

    slide.addText('⚡ COMPUTATIONAL LATENCY COMPARISON', {
        x: 1.1,
        y: 4.0,
        w: 7.8,
        h: 0.25,
        fontSize: 11,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('• Traditional BVSE Calculation: 30 to 60 minutes per structure.\n• IonCast AI Pipeline: < 0.01 seconds (10 milliseconds) per structure.\n• Net Throughput Acceleration: > 250,000x faster execution with lab-validated accuracy.', {
        x: 1.1,
        y: 4.3,
        w: 7.8,
        h: 0.7,
        fontSize: 10.5,
        color: TEXT_DARK,
        fontFace: 'Arial',
        margin: 0
    });
}

// ==========================================
// SLIDE 12: Real-World Software GUI & Validation
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Deployment & Tooling', 'Interactive Screening GUI & Batch Pipeline');

    // Left Column
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 1.4,
        w: 3.6,
        h: 3.7,
        fill: { color: CARD_BG },
        line: { color: CARD_BORDER, width: 1 }
    });

    slide.addText('Turnkey Battery Screening Pipeline', {
        x: 1.0,
        y: 1.6,
        w: 3.2,
        h: 0.45,
        fontSize: 13,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    const guiPoints = [
        { title: 'Interactive Parameter Tuning', desc: 'Real-time temperature control (K) and toggleable v6 Obliex grain-boundary correction.' },
        { title: 'High-Throughput CIF Batching', desc: 'Drag-and-drop folders of hundreds of CIF crystal files for instant bulk evaluation.' },
        { title: 'Instant JSON & CSV Reports', desc: 'Auto-exports activation barriers (Ea), bulk conductivities, and corrected pellet conductivities.' }
    ];

    guiPoints.forEach((gp, idx) => {
        const gy = 2.15 + idx * 0.9;
        slide.addText(`✔ ${gp.title}:`, {
            x: 1.0,
            y: gy,
            w: 3.2,
            h: 0.25,
            fontSize: 10.5,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(gp.desc, {
            x: 1.15,
            y: gy + 0.22,
            w: 3.05,
            h: 0.6,
            fontSize: 9.5,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });

    // Right Column: GUI Screenshot (Maintain Aspect Ratio)
    slide.addImage({
        path: GUI_IMG,
        x: 4.6,
        y: 1.55,
        w: 4.6,
        h: 1.25 // 1024x278 ratio ~ 3.68 -> 4.6 / 3.68 = 1.25
    });

    // Additional info card below image
    slide.addShape(pres.ShapeType.rect, {
        x: 4.6,
        y: 3.0,
        w: 4.6,
        h: 2.1,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    slide.addText('Live Inference Example on Demo Materials', {
        x: 4.8,
        y: 3.15,
        w: 4.2,
        h: 0.25,
        fontSize: 11,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    slide.addText('• LLZO (mp-1185215): Ea = 0.3545 eV, σ_corr = 1.245e-03 S/cm\n• Li3BN2 (5bz): Ea = 0.2946 eV, σ_corr = 1.192e-05 S/cm\n• LGPS (mtn): Ea = 0.2547 eV, σ_corr = 2.031e+00 S/cm\n• All 8 structures featurized & evaluated in < 0.08 seconds total.', {
        x: 4.8,
        y: 3.45,
        w: 4.2,
        h: 1.5,
        fontSize: 10,
        color: TEXT_BODY,
        fontFace: 'Arial',
        margin: 0
    });
}

// ==========================================
// SLIDE 13: Scientific Boundaries & Model Limitations
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Scope & Governance', 'Scientific Boundaries & Model Limitations');

    // Supported Column
    slide.addShape(pres.ShapeType.rect, {
        x: 0.8,
        y: 1.4,
        w: 4.05,
        h: 3.7,
        fill: { color: CARD_BG },
        line: { color: CARD_BORDER, width: 1 }
    });

    slide.addText('Supported Scope (High Reliability) ✔', {
        x: 1.05,
        y: 1.6,
        w: 3.55,
        h: 0.35,
        fontSize: 13,
        bold: true,
        color: ACCENT_GREEN,
        fontFace: 'Arial',
        margin: 0
    });

    const supp = [
        { title: 'Lithium Solid Electrolytes', desc: 'Oxides, Sulfides, Halides, Phosphates, and Nitrides with 3D crystalline frameworks.' },
        { title: 'Rare Earth Framework Scaffolding', desc: 'Fully calibrated on La, Y, Sc, Er, Gd, Lu cation networks (Garnets, Halides).' },
        { title: 'High-Throughput Material Ranking', desc: 'Rapidly prioritizes top 1% fast-ion conductors from 100,000+ candidate structures.' }
    ];

    supp.forEach((s, idx) => {
        const sy = 2.05 + idx * 0.95;
        slide.addText(`• ${s.title}:`, {
            x: 1.05,
            y: sy,
            w: 3.55,
            h: 0.22,
            fontSize: 11,
            bold: true,
            color: TEXT_DARK,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(s.desc, {
            x: 1.2,
            y: sy + 0.22,
            w: 3.4,
            h: 0.65,
            fontSize: 10,
            color: TEXT_MUTED,
            fontFace: 'Arial',
            margin: 0
        });
    });

    // Out of Domain Column
    slide.addShape(pres.ShapeType.rect, {
        x: 5.15,
        y: 1.4,
        w: 4.05,
        h: 3.7,
        fill: { color: PRIMARY_LIGHT },
        line: { color: PRIMARY_MUTED, width: 1 }
    });

    slide.addText('Out-of-Domain Boundaries ⚠️', {
        x: 5.4,
        y: 1.6,
        w: 3.55,
        h: 0.35,
        fontSize: 13,
        bold: true,
        color: PRIMARY,
        fontFace: 'Arial',
        margin: 0
    });

    const limits = [
        { title: 'Mixed Conductors / Cathodes', desc: 'Cathode intercalation materials (LiCoO2, LiFePO4) where electronic conductivity (σe) dominates.' },
        { title: 'Amorphous Polymers / Liquids', desc: 'Polymer electrolytes (PEO) or liquids lacking fixed 3D crystallographic lattice coordinates.' },
        { title: 'Multivalent Redox Active Cations', desc: 'Ions prone to reduction at low voltage (Ce4+/Ce3+, Eu3+/Eu2+), causing electronic leakage.' },
        { title: 'Non-Lithium Ion Transporters', desc: 'Na+, Mg2+, Zn2+ conductors require retrained target descriptors.' }
    ];

    limits.forEach((l, idx) => {
        const ly = 2.05 + idx * 0.72;
        slide.addText(`• ${l.title}:`, {
            x: 5.4,
            y: ly,
            w: 3.55,
            h: 0.22,
            fontSize: 10.5,
            bold: true,
            color: PRIMARY,
            fontFace: 'Arial',
            margin: 0
        });
        slide.addText(l.desc, {
            x: 5.55,
            y: ly + 0.2,
            w: 3.4,
            h: 0.45,
            fontSize: 9.5,
            color: TEXT_BODY,
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// ==========================================
// SLIDE 14: Conclusion & Key Takeaways
// ==========================================
{
    const slide = pres.addSlide();
    slide.background = { color: BG_LIGHT };
    addSlideHeader(slide, 'Summary & Impact', 'IonCast: Key Takeaways & Research Impact');

    const pillars = [
        {
            icon: '⚡',
            title: 'Ultrafast Discovery',
            stat: '< 10 ms',
            desc: 'Over 250,000x faster than traditional BVSE/DFT, enabling high-throughput screening of massive material databases in minutes.'
        },
        {
            icon: '🎯',
            title: 'Lab-Validated Accuracy',
            stat: '81.6% Error Drop',
            desc: 'v6 Obliex domain adaptation bridges the gap between single-crystal theory and sintered pellet impedance spectroscopy.'
        },
        {
            icon: '🌐',
            title: 'Comprehensive Scope',
            stat: '5 Major Families',
            desc: 'Validated across Garnets, Sulfides, Halides, NASICONs, and Perovskites spanning over 9,956 lithium solid-state materials.'
        }
    ];

    pillars.forEach((p, idx) => {
        const x = 0.8 + idx * 2.85;
        slide.addShape(pres.ShapeType.rect, {
            x: x,
            y: 1.4,
            w: 2.7,
            h: 3.7,
            fill: { color: idx === 1 ? PRIMARY_LIGHT : CARD_BG },
            line: { color: idx === 1 ? PRIMARY : CARD_BORDER, width: idx === 1 ? 1.5 : 1 }
        });

        slide.addText(p.icon, {
            x: x + 0.15,
            y: 1.6,
            w: 2.4,
            h: 0.4,
            fontSize: 22,
            align: 'center',
            margin: 0
        });

        slide.addText(p.stat, {
            x: x + 0.15,
            y: 2.1,
            w: 2.4,
            h: 0.4,
            fontSize: 18,
            bold: true,
            color: PRIMARY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(p.title, {
            x: x + 0.15,
            y: 2.55,
            w: 2.4,
            h: 0.35,
            fontSize: 14,
            bold: true,
            color: TEXT_DARK,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });

        slide.addText(p.desc, {
            x: x + 0.2,
            y: 3.05,
            w: 2.3,
            h: 1.8,
            fontSize: 10.5,
            color: TEXT_BODY,
            align: 'center',
            fontFace: 'Arial',
            margin: 0
        });
    });
}

// Generate the PPTX File
const outputPath = path.join(__dirname, 'IonCast_Presentation.pptx');
pres.writeFile({ fileName: outputPath })
    .then(() => {
        console.log(`Presentation successfully saved to: ${outputPath}`);
    })
    .catch((err) => {
        console.error('Error generating presentation:', err);
        process.exit(1);
    });
