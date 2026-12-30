// @ts-check
// The shared max-models docs setup (@max-models/maxpages): served at
// https://max-models.github.io/plasmacoll/, with math, the API reference and a link check.
import { defineDocs } from '@max-models/maxpages';

export default defineDocs({
	repo: 'plasmacoll',
	title: 'plasmacoll',
	description: 'Null-collision Monte Carlo collisions of charged particles with neutral gases.',
	pythonPackage: 'plasmacoll',
	// the method cards: a Numerics section with the overview (numerics/index.mdx) and one page per
	// module, in the order of the model, and a Numerics section on each method's API page
	methodcard: {
		pages: true,
		index: false,
		labels: {
			'plasmacoll.mcc': 'Null-collision method',
			'plasmacoll.process': 'Collision kinematics',
			'plasmacoll.background': 'Neutral backgrounds',
			'plasmacoll.cross_sections': 'Cross sections',
			'plasmacoll.rates': 'Rate coefficients',
			'plasmacoll.boltzmann': 'Two-term Boltzmann solver',
			'plasmacoll.charge_states': 'Charge states',
			'plasmacoll.beam_gas': 'Beam in gas',
			'plasmacoll.redbook': 'Redbook tables',
			'plasmacoll.proton_excitation': 'Excitation by protons',
			'plasmacoll.charge_exchange': 'Proton-hydrogen charge exchange',
			'plasmacoll.janev': 'Hydrogen molecule and H⁻',
			'plasmacoll.atomic_hydrogen': 'Hydrogen atoms',
			'plasmacoll.hydrogen_elastic': 'Elastic e + H, H₂',
			'plasmacoll.secondaries': 'Secondary electrons',
			'plasmacoll.surfaces': 'Surface yields',
			'plasmacoll.sputtering': 'Sputtered atoms',
			'plasmacoll.argon': 'Argon',
			'plasmacoll.metals': 'Metals',
			'plasmacoll.caesium': 'Caesium',
			'plasmacoll.fusion': 'Fusion reactions',
			'plasmacoll.vibrational': 'Vibrational populations',
			'plasmacoll.vibrational_kinetics': 'Vibrational kinetics',
			'plasmacoll.population': 'Merging and splitting',
			'plasmacoll.reactor': 'Zero-dimensional reactor',
			'plasmacoll.markers': 'Markers',
			'plasmacoll.coulomb': 'Binary Coulomb collisions',
			'plasmacoll.landau': 'Landau collisions',
			'plasmacoll.dsmc': 'DSMC collisions',
			'plasmacoll.reactions': 'Reactions between markers',
		},
	},
	nav: [
		{ label: 'Getting started', link: '/getting-started/installation/' },
		{ label: 'Examples', link: '/examples/' },
		{ label: 'Numerics', link: '/numerics/' },
		{ label: 'Development', link: '/development/docs/' },
		{ label: 'API', link: '/api/plasmacoll/' },
	],
	sidebar: [
		{
			label: 'Getting started',
			items: [
				{ label: 'Installation', slug: 'getting-started/installation' },
				{ label: 'Quickstart', slug: 'getting-started/quickstart' },
				{ label: 'Live demo', slug: 'getting-started/live-demo' },
			],
		},
		{
			label: 'Guides',
			items: [{ autogenerate: { directory: 'guides' } }],
		},
		{
			label: 'Examples',
			items: [{ autogenerate: { directory: 'examples' } }],
		},
		{
			label: 'Development',
			items: [
				{ label: 'Building the docs', slug: 'development/docs' },
				{ label: 'Publishing', slug: 'development/publishing' },
			],
		},
	],
});
