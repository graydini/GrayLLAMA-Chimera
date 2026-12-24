import type { ApiThreejsSceneFields } from '#lib/types/index.ts';

/**
 * Turns the compact three.js scene fields from the native threejs_scene head
 * into a standalone three.js HTML page. The page loads the three.js build that
 * the chat app serves next to itself, so the HTML preview dialog can render it.
 */

function number(value: number | undefined): number {
	return Number.isFinite(value) ? (value as number) : 0;
}

function clampUnit(value: number | undefined): number {
	return Math.min(1, Math.max(0, number(value)));
}

function args(values: number[] | undefined): string {
	return [0, 1, 2].map((index) => number(values?.[index]).toFixed(5)).join(',');
}

function srgbToLinear(value: number | undefined): number {
	const c = clampUnit(value);
	return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function linearColorArgs(values: number[] | undefined): string {
	return [0, 1, 2]
		.map((index) => srgbToLinear(values?.[index]).toFixed(5))
		.join(',');
}

function objectJs(object: ApiThreejsSceneFields['objects'][number], index: number): string {
	const type = object.type;
	const sx = Math.max(number(object.size?.[0]), 0.01);
	const sy = Math.max(number(object.size?.[1]), 0.01);
	const sz = Math.max(number(object.size?.[2]), 0.01);
	let geometry: string;
	let materialExtra = '';

	if (type === 'cylinder') {
		const radius = Math.max(0.25 * (sx + sz), 0.001);
		geometry = `new THREE.CylinderGeometry(${radius.toFixed(5)},${radius.toFixed(5)},${sy.toFixed(5)},24)`;
	} else if (type === 'cone') {
		const radius = Math.max(0.25 * (sx + sz), 0.001);
		geometry = `new THREE.ConeGeometry(${radius.toFixed(5)},${sy.toFixed(5)},24)`;
	} else if (type === 'sphere') {
		geometry = 'new THREE.SphereGeometry(0.5,24,16)';
	} else if (type === 'polyhedron') {
		geometry = 'new THREE.IcosahedronGeometry(0.5,0)';
	} else if (type === 'torus') {
		const tube = Math.max(sy * 0.5, 0.001);
		const major = Math.max(sx * 0.5 - tube, 0.001);
		geometry = `new THREE.TorusGeometry(${major.toFixed(5)},${tube.toFixed(5)},16,32)`;
		materialExtra = ',side:THREE.DoubleSide';
	} else if (type === 'flat') {
		geometry = `new THREE.PlaneGeometry(${sx.toFixed(5)},${sy.toFixed(5)})`;
		materialExtra = ',side:THREE.DoubleSide';
	} else {
		geometry = `new THREE.BoxGeometry(${sx.toFixed(5)},${sy.toFixed(5)},${sz.toFixed(5)})`;
	}

	const scale =
		type === 'sphere' || type === 'polyhedron'
			? `m_${index}.scale.set(${sx.toFixed(5)},${sy.toFixed(5)},${sz.toFixed(5)});`
			: '';

	return (
		`const m_${index} = new THREE.Mesh(${geometry}, new THREE.MeshStandardMaterial({color:new THREE.Color(${linearColorArgs(object.color)}),` +
		`metalness:${clampUnit(object.metalness).toFixed(4)},roughness:${clampUnit(object.roughness).toFixed(4)}${materialExtra}}));` +
		`m_${index}.position.set(${args(object.position)});m_${index}.rotation.set(${args(object.rotation)});` +
		`${scale}scene.add(m_${index});`
	);
}

export function threejsSceneHtml(fields: ApiThreejsSceneFields): string {
	const objects = fields.objects ?? [];
	const objectsJs = objects.map((object, index) => objectJs(object, index));
	const camera = fields.camera;
	const target = [0, 1, 2].map((index) => number(camera?.target?.[index]));
	const distance = number(camera?.distance);
	const elevation = number(camera?.elevation);
	const azimuth = number(camera?.azimuth);
	const fov = number(camera?.fov);
	const px = target[0] + distance * Math.cos(elevation) * Math.sin(azimuth);
	const py = target[1] + distance * Math.sin(elevation);
	const pz = target[2] + distance * Math.cos(elevation) * Math.cos(azimuth);
	const ambient = fields.lights?.ambient;
	const sun = fields.lights?.directional;
	const background = args(fields.background);

	const script = [
		'const WIDTH=1100, HEIGHT=800;',
		'const scene = new THREE.Scene();',
		`scene.background = new THREE.Color(${background});`,
		'const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});',
		'renderer.setPixelRatio(1);',
		'renderer.setSize(WIDTH, HEIGHT);',
		'renderer.outputEncoding = THREE.sRGBEncoding;',
		'renderer.toneMapping = THREE.ACESFilmicToneMapping;',
		'renderer.toneMappingExposure = 1.05;',
		'document.body.appendChild(renderer.domElement);',
		`const camera = new THREE.PerspectiveCamera(${fov.toFixed(5)}, WIDTH/HEIGHT, 0.01, 1000);`,
		`camera.position.set(${px.toFixed(5)}, ${py.toFixed(5)}, ${pz.toFixed(5)});`,
		`camera.lookAt(${args(camera?.target)});`,
		`scene.add(new THREE.AmbientLight(new THREE.Color(${linearColorArgs(ambient?.color)}), ${number(ambient?.intensity).toFixed(5)}));`,
		`const sun = new THREE.DirectionalLight(new THREE.Color(${linearColorArgs(sun?.color)}), ${number(sun?.intensity).toFixed(5)});`,
		`sun.position.set(${(
			target[0] + number(sun?.direction?.[0]) * 10.0
		).toFixed(5)}, ${(target[1] + number(sun?.direction?.[1]) * 10.0).toFixed(5)}, ${(
			target[2] + number(sun?.direction?.[2]) * 10.0
		).toFixed(5)});`,
		`sun.target.position.set(${args(camera?.target)});`,
		'scene.add(sun); scene.add(sun.target);',
		...objectsJs,
		'renderer.render(scene, camera);',
		'window.__done = true;'
	].join('\n');

	return [
		'<!DOCTYPE html>',
		'<html><head><meta charset="utf-8"><title>three.js scene reaction</title>',
		'<style>html,body{margin:0;padding:0;background:#000;overflow:hidden}canvas{display:block}</style></head>',
		'<body>',
		'<script src="./three.min.js"></script>',
		'<script>',
		script,
		'</script>',
		'</body></html>'
	].join('\n');
}

/** The assistant message content: an HTML code block with the preview button. */
export function threejsSceneMessage(fields: ApiThreejsSceneFields): string {
	return '```html\n' + threejsSceneHtml(fields) + '\n```';
}
