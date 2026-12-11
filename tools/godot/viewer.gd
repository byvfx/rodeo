extends Node3D
## Plays a RODEO rollout exported as animated glTF, frame by frame.
##
##   godot --path tools/godot -- --glb <file.glb> [--check] [--no-play] [--quit]
##
## --check  compares every piece's transform at the frames listed in <file>.expected.json with the
##          values from the simulation file and writes <file>.godot_check.json (exit code 1 on failure).
## --quit   leaves after the last frame (use with --write-movie to record exactly one pass).
## --no-play  with --check: leave right after the check (works with --headless, so no window opens).
## Without --quit the rollout loops; Space pauses, Left/Right step a frame, R restarts.

const POSITION_TOL := 2e-5   # metres (glTF stores float32)
const ROTATION_TOL := 1e-4   # largest matrix-entry difference

var player: AnimationPlayer
var animation_name: StringName
var fps := 60.0
var frame_count := 1
var frame := 0
var paused := false
var quit_at_end := false
var label: Label


func _ready() -> void:
	var args := _parse_args()
	var glb: String = args.get("glb", "")
	if glb == "":
		push_error("usage: godot --path tools/godot -- --glb <file.glb> [--check] [--quit]")
		get_tree().quit(2)
		return
	quit_at_end = args.has("quit")

	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var error := document.append_from_file(glb, state)
	if error != OK:
		push_error("cannot read %s (error %d)" % [glb, error])
		get_tree().quit(2)
		return
	var expected := _read_json(glb.get_basename() + ".expected.json")
	if not expected.is_empty():
		fps = expected["fps"]
	# Godot resamples glTF animation when it builds the scene (30 fps by default): ask for the file's rate.
	var rollout := document.generate_scene(state, fps)
	add_child(rollout)

	var players := rollout.find_children("*", "AnimationPlayer", true, false)
	if players.is_empty():
		push_error("%s has no animation" % glb)
		get_tree().quit(2)
		return
	player = players[0]
	animation_name = player.get_animation_list()[0]
	var animation := player.get_animation(animation_name)
	player.play(animation_name)
	# Never advance on its own: every displayed frame is an explicit seek to a stored frame.
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL

	if player.get_animation_list().size() != 1:
		push_warning("%s has %d animations; playing only %s" % [glb, player.get_animation_list().size(),
				animation_name])
	if not expected.is_empty():
		frame_count = int(expected["stored_frames"])
	else:
		frame_count = int(round(animation.length * fps)) + 1

	if args.has("debug"):
		print("animations ", player.get_animation_list(), " tracks ", animation.get_track_count(),
				" length ", animation.length, " root ", player.root_node)
		for t in min(4, animation.get_track_count()):
			print("  track ", animation.track_get_path(t), " type ", animation.track_get_type(t),
					" keys ", animation.track_get_key_count(t))
		var probe := rollout.find_child("piece0", true, false) as Node3D
		print("  piece0 path ", probe.get_path(), " at ", probe.global_position)
		_seek(60)
		print("  after seek: time ", player.current_animation_position, " piece0 ", probe.global_position)
	_build_stage(rollout)
	if args.has("check"):
		var passed := _check(rollout, expected, glb, animation.length)
		if not passed or args.has("no-play"):
			get_tree().quit(0 if passed else 1)
			return
	_show(0)


func _process(_delta: float) -> void:
	if player == null:
		return
	if not paused:
		_show(frame)
		frame += 1
		if frame >= frame_count:
			if quit_at_end:
				get_tree().quit(0)
			frame = 0


func _unhandled_key_input(event: InputEvent) -> void:
	if not event.pressed:
		return
	match event.keycode:
		KEY_SPACE:
			paused = not paused
		KEY_R:
			frame = 0
		KEY_RIGHT:
			paused = true
			frame = min(frame + 1, frame_count - 1)
			_show(frame)
		KEY_LEFT:
			paused = true
			frame = max(frame - 1, 0)
			_show(frame)
		KEY_ESCAPE:
			get_tree().quit(0)


func _show(index: int) -> void:
	_seek(index)
	if label != null:
		label.text = "frame %d / %d" % [index + 1, frame_count]


func _build_stage(rollout: Node) -> void:
	var cameras := rollout.find_children("*", "Camera3D", true, false)
	if not cameras.is_empty():
		cameras[0].make_current()

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50.0, 35.0, 0.0)
	sun.light_energy = 1.0
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 40.0
	add_child(sun)

	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.62, 0.62, 0.60)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.9, 0.93, 1.0)
	environment.ambient_light_energy = 0.3
	environment.ssao_enabled = true
	environment.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	var world := WorldEnvironment.new()
	world.environment = environment
	add_child(world)

	if not OS.get_cmdline_user_args().has("--no-label"):
		var layer := CanvasLayer.new()
		label = Label.new()
		label.position = Vector2(24, 18)
		label.add_theme_color_override("font_color", Color(0, 0, 0, 0.8))
		label.add_theme_font_size_override("font_size", 22)
		layer.add_child(label)
		add_child(layer)


func _check(rollout: Node, expected: Dictionary, glb: String, length: float) -> bool:
	if expected.is_empty():
		push_error("no %s.expected.json next to the glb" % glb.get_basename())
		return false
	var names: Array = expected["names"]
	var nodes: Array[Node3D] = []
	for piece in names:
		var node := rollout.find_child(piece, true, false) as Node3D
		if node == null:
			push_error("piece %s is missing from the imported scene" % piece)
			return false
		nodes.append(node)
	var rows := []
	var worst_position := 0.0
	var worst_rotation := 0.0
	for i in expected["frames"].size():
		var stored_frame := int(expected["frames"][i])
		_seek(stored_frame)
		var position_error := 0.0
		var rotation_error := 0.0
		for b in names.size():
			var have := nodes[b].global_transform
			var p: Array = expected["position"][i][b]
			var r: Array = expected["rotation"][i][b]
			position_error = max(position_error, have.origin.distance_to(Vector3(p[0], p[1], p[2])))
			for row in 3:
				for column in 3:
					# Basis[column] is a column vector; the json is row-major.
					rotation_error = max(rotation_error, abs(have.basis[column][row] - r[row][column]))
		rows.append({"frame": stored_frame, "max_position_error_m": position_error,
				"max_rotation_error": rotation_error})
		worst_position = max(worst_position, position_error)
		worst_rotation = max(worst_rotation, rotation_error)
	var passed := worst_position <= POSITION_TOL and worst_rotation <= ROTATION_TOL
	var report := {
		"godot": Engine.get_version_info()["string"], "glb": glb, "pieces": names.size(),
		"animation_length_s": length, "expected_length_s": (frame_count - 1) / fps,
		"frames": rows, "max_position_error_m": worst_position, "max_rotation_error": worst_rotation,
		"position_tolerance_m": POSITION_TOL, "rotation_tolerance": ROTATION_TOL, "passed": passed,
	}
	var file := FileAccess.open(glb.get_basename() + ".godot_check.json", FileAccess.WRITE)
	file.store_string(JSON.stringify(report, "  "))
	file.close()
	print("godot check %s: position %s m, rotation %s, %s" % [glb.get_file(), worst_position,
			worst_rotation, "passed" if passed else "FAILED"])
	return passed


func _read_json(path: String) -> Dictionary:
	if not FileAccess.file_exists(path):
		return {}
	var parsed = JSON.parse_string(FileAccess.get_file_as_string(path))
	return parsed if parsed is Dictionary else {}


func _parse_args() -> Dictionary:
	var out := {}
	var args := OS.get_cmdline_user_args()
	var i := 0
	while i < args.size():
		var key := args[i].trim_prefix("--")
		if key == "glb" and i + 1 < args.size():
			out[key] = args[i + 1]
			i += 1
		else:
			out[key] = true
		i += 1
	return out


func _seek(index: int) -> void:
	player.seek(index / fps, true)
	player.advance(0.0)
