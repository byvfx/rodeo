extends Node3D
## Plays a RODEO rollout exported as animated glTF, frame by frame.
##
##   godot --path tools/godot -- --glb <file.glb> [--check] [--no-play] [--quit]
##
## --check    compares every piece's transform at the frames listed in <file>.expected.json with the
##            values from the simulation file and writes <file>.godot_check.json (exit code 1 on failure).
## --no-play  with --check: leave right after the check (works with --headless, so no window opens).
## --quit     leaves after the last frame (use with --write-movie to record exactly one pass).
## --player   apply the animation with Godot's AnimationPlayer instead of sampling the tracks here
##            (shows what a plain import gives; see the note in _seek).
## Without --quit the rollout loops in real time (the file's frame rate, independent of the display's);
## Space pauses, Left/Right step one frame from the one on screen, R restarts, Esc quits.
## With --quit or --write-movie every rendered frame shows the next stored frame.

const POSITION_TOL := 2e-5   # metres (glTF stores float32)
const ROTATION_TOL := 1e-4   # largest matrix-entry difference

var animation: Animation
var player: AnimationPlayer
var use_player := false
var pieces: Array[Dictionary] = []   # {node, position track, rotation track}
var fps := 60.0
var frame_count := 1
var frame := 0             # the stored frame on screen
var clock := 0.0           # playback time of the frame on screen [s]; drives interactive playback
var started := false
var paused := false
var quit_at_end := false
var frame_locked := false  # one stored frame per rendered frame (recording), instead of following the clock
var label: Label


func _ready() -> void:
	var args := _parse_args()
	var glb: String = args.get("glb", "")
	if glb == "":
		push_error("usage: godot --path tools/godot -- --glb <file.glb> [--check] [--no-play] [--quit]")
		get_tree().quit(2)
		return
	quit_at_end = args.has("quit")
	# A recording must hold every stored frame exactly once whatever the machine's speed. A window on
	# screen follows elapsed time, so a 60 fps rollout plays at the same speed on a 60 or 144 Hz display.
	frame_locked = quit_at_end or OS.has_feature("movie")
	use_player = args.has("player")
	if quit_at_end:
		# Recording run: do not take the keyboard away from whoever is working on this machine.
		get_window().set_flag(Window.FLAG_NO_FOCUS, true)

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
	# It can also trim the animation and drop tracks whose keys are almost equal: keep everything.
	var rollout := document.generate_scene(state, fps, false, false)
	add_child(rollout)

	var players := rollout.find_children("*", "AnimationPlayer", true, false)
	if players.is_empty():
		push_error("%s has no animation" % glb)
		get_tree().quit(2)
		return
	player = players[0]
	var animations := player.get_animation_list()
	if animations.size() != 1:
		push_warning("%s has %d animations; playing only %s" % [glb, animations.size(), animations[0]])
	animation = player.get_animation(animations[0])
	if use_player:
		player.play(animations[0])
		# Never advance on its own: every displayed frame is an explicit seek to a stored frame.
		player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	else:
		player.active = false
	var root := player.get_node(player.root_node)
	var by_node := {}
	for track in animation.get_track_count():
		var node := root.get_node_or_null(animation.track_get_path(track)) as Node3D
		if node == null:
			continue
		if not by_node.has(node):
			by_node[node] = {"node": node, "position": -1, "rotation": -1}
		match animation.track_get_type(track):
			Animation.TYPE_POSITION_3D:
				by_node[node]["position"] = track
			Animation.TYPE_ROTATION_3D:
				by_node[node]["rotation"] = track
	for entry in by_node.values():
		pieces.append(entry)

	if not expected.is_empty():
		frame_count = int(expected["stored_frames"])
	else:
		frame_count = int(round(animation.length * fps)) + 1

	_build_stage(rollout)
	if args.has("check"):
		var passed := _check(rollout, expected, glb)
		if not passed or args.has("no-play"):
			get_tree().quit(0 if passed else 1)
			return
	_show(0)


func _process(delta: float) -> void:
	if animation == null or paused:
		return
	var next := frame
	if not started:
		started = true   # frame 0 is on screen since _ready: it gets this rendered frame to itself
	elif frame_locked:
		next = frame + 1
	else:
		clock += delta
		var length := frame_count / fps
		if clock >= length:
			clock = fmod(clock, length)
		next = mini(int(clock * fps + 1e-6), frame_count - 1)   # 1e-6: 60 × (1/60 summed 60 times) is 59.99…
	if next < frame_count and next != frame:
		_show(next)
	if quit_at_end and frame >= frame_count - 1:
		get_tree().quit(0)
	elif frame_locked and next >= frame_count:
		_show(0)


func _unhandled_key_input(event: InputEvent) -> void:
	if not event.pressed:
		return
	match event.keycode:
		KEY_SPACE:
			paused = not paused
		KEY_R:
			_step_to(0)
		KEY_RIGHT:
			paused = true
			_step_to(mini(frame + 1, frame_count - 1))
		KEY_LEFT:
			paused = true
			_step_to(maxi(frame - 1, 0))
		KEY_ESCAPE:
			get_tree().quit(0)


## Jump to a stored frame and restart the playback clock there, so playing on continues from it.
func _step_to(index: int) -> void:
	_show(index)
	clock = index / fps


func _show(index: int) -> void:
	_seek(index)
	frame = index
	if label != null:
		label.text = "frame %d / %d" % [index + 1, frame_count]


## Put every piece at stored frame `index`.
## The tracks are sampled here and written to the nodes as quaternions. Godot 4.2's AnimationPlayer
## gives the same positions, but its rotations came out up to 0.2 degrees off for pieces lying on their
## side (within a fraction of a degree of a 90 degree pitch), although the track keys are right:
## measured with --player --check on the collapsing AVBD wall.
func _seek(index: int) -> void:
	var time := index / fps
	if use_player:
		player.seek(time, true)
		player.advance(0.0)
		return
	for piece in pieces:
		var node: Node3D = piece["node"]
		if piece["position"] >= 0:
			node.position = animation.position_track_interpolate(piece["position"], time)
		if piece["rotation"] >= 0:
			node.quaternion = animation.rotation_track_interpolate(piece["rotation"], time)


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


func _check(rollout: Node, expected: Dictionary, glb: String) -> bool:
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
	var finite := true   # max() and > both skip a NaN, so a non-finite transform has to be caught by name
	for i in expected["frames"].size():
		var stored_frame := int(expected["frames"][i])
		_seek(stored_frame)
		var position_error := 0.0
		var rotation_error := 0.0
		var worst_piece := ""
		for b in names.size():
			var have := nodes[b].global_transform
			if not have.is_finite():
				finite = false
			var p: Array = expected["position"][i][b]
			var r: Array = expected["rotation"][i][b]
			position_error = max(position_error, have.origin.distance_to(Vector3(p[0], p[1], p[2])))
			for row in 3:
				for column in 3:
					# Basis[column] is a column vector; the json is row-major.
					var difference: float = abs(have.basis[column][row] - r[row][column])
					if difference > rotation_error:
						rotation_error = difference
						worst_piece = names[b]
		rows.append({"frame": stored_frame, "max_position_error_m": position_error,
				"max_rotation_error": rotation_error, "worst_rotation_piece": worst_piece})
		worst_position = max(worst_position, position_error)
		worst_rotation = max(worst_rotation, rotation_error)
	var passed := finite and worst_position <= POSITION_TOL and worst_rotation <= ROTATION_TOL
	var report := {
		"godot": Engine.get_version_info()["string"], "glb": glb, "pieces": names.size(),
		"applied_by": "AnimationPlayer" if use_player else "viewer",
		"tracks": animation.get_track_count(),
		"animation_length_s": animation.length, "expected_length_s": (frame_count - 1) / fps,
		"frames": rows, "max_position_error_m": worst_position, "max_rotation_error": worst_rotation,
		"position_tolerance_m": POSITION_TOL, "rotation_tolerance": ROTATION_TOL, "finite": finite, "passed": passed,
	}
	var suffix := ".godot_player_check.json" if use_player else ".godot_check.json"
	var file := FileAccess.open(glb.get_basename() + suffix, FileAccess.WRITE)
	file.store_string(JSON.stringify(report, "  "))
	file.close()
	print("godot check %s (%s): position %s m, rotation %s, %s" % [glb.get_file(), report["applied_by"],
			worst_position, worst_rotation, "passed" if passed else "FAILED"])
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
