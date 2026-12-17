function contact_viewer(csv_path, atlas_name, vertices, faces, identity)
%CONTACT_VIEWER Visualize contact coordinates in MNI space on a Lead-DBS atlas.
%
% Optional MNI surface vertices and one-based faces belong to the applied result.
if nargin < 3
    vertices = [];
    faces = [];
    identity = '';
end

% Bring an already open result to the front without rendering the atlas again.
key = {csv_path, atlas_name, identity};
for fig = findall(groot, 'Type', 'figure', 'Tag', 'LFPTensorPipeContacts')'
    if isequal(getappdata(fig, 'Result'), key)
        atlasFig = getappdata(fig, 'AtlasFigure');
        if isgraphics(atlasFig)
            figure(atlasFig);
            figure(fig);
            return;
        end
    end
end

T = readtable(csv_path);
coords = T{:, {'mni_x','mni_y','mni_z'}};
coords(any(isnan(coords),2),:) = [];
main_fig = ea_mnifigure(atlas_name);
main_ax = main_fig.CurrentAxes;
hold(main_ax, 'on');
radius = 0.127;
color = [0.4, 1, 1];
h_spheres = add_spheres(main_ax, coords, radius, color);
if ~isempty(vertices)
    h_geometry = patch(main_ax,'Faces', faces, 'Vertices', vertices, ...
        'FaceColor', [1 .67 .2], 'EdgeColor', 'none', 'FaceAlpha', 0.7);
end

qc_fig = figure('Name', 'Contact Display', 'Tag', 'LFPTensorPipeContacts', ...
    'NumberTitle', 'off', 'MenuBar', 'none', 'ToolBar', 'none', ...
    'Units', 'pixels', 'Position', [100 100 285 202]);
setappdata(qc_fig,'Result',key);
setappdata(qc_fig,'AtlasFigure',main_fig);
addlistener(main_fig, 'ObjectBeingDestroyed', @close_controls);
uicontrol(qc_fig,'Style','checkbox','String','Representative points', ...
    'Value',1,'Position',[12 166 249 28],'Callback',@toggle_points, ...
    'TooltipString','Show the representative MNI coordinates selected for each channel.');
uicontrol(qc_fig,'Style','text','String','Radius','Position',[8 136 55 18]);
radiusTip = 'Adjust the display radius of representative points in millimeters.';
radius_slider = uicontrol(qc_fig,'Style','slider','Min',0.01,'Max',1, ...
    'Value',radius,'Position',[65 135 140 22],'Callback',@onRadiusChange, ...
    'TooltipString',radiusTip);
radius_edit = uicontrol(qc_fig,'Style','edit','String',sprintf('%.3f',radius), ...
    'Position',[211 134 64 23],'Callback',@onRadiusEdit,'TooltipString',radiusTip);
uicontrol(qc_fig,'Style','pushbutton','String','Pick Color','Position',[10 99 126 27], ...
    'Callback',@onPickColor,'TooltipString','Choose the display color of representative points.');
if ~isempty(vertices)
    uicontrol(qc_fig,'Style','checkbox','String','Contact geometry', ...
        'Value',1,'Position',[12 57 249 28],'Callback',@toggle_geometry, ...
        'TooltipString','Show the reconstructed contact envelopes mapped to MNI space.');
    uicontrol(qc_fig,'Style','text','String','Opacity','Position',[8 23 55 18]);
    opacity_value = uicontrol(qc_fig,'Style','text','String','0.70','Position',[211 23 64 18]);
    uicontrol(qc_fig,'Style','slider','Min',0,'Max',1,'Value',0.7, ...
        'Position',[65 22 140 22],'Callback',@change_opacity, ...
        'TooltipString','Adjust contact geometry transparency without changing overlap calculations.');
end
drawnow;

    function close_controls(~,~)
        if isgraphics(qc_fig), delete(qc_fig); end
    end

    function toggle_points(src,~)
        set(h_spheres,'Visible',matlab.lang.OnOffSwitchState(src.Value));
    end

    function toggle_geometry(src,~)
        set(h_geometry,'Visible',matlab.lang.OnOffSwitchState(src.Value));
    end

    function change_opacity(src,~)
        h_geometry.FaceAlpha = src.Value;
        opacity_value.String = sprintf('%.2f',src.Value);
    end

    function update_spheres()
        if ~isempty(h_spheres)
            h_spheres.Vertices = h_spheres.UserData.centers + radius*h_spheres.UserData.unit;
        end
    end

    function onRadiusChange(src, ~)
        radius = get(src, 'Value');
        set(radius_edit, 'String', sprintf('%.3f', radius));
        update_spheres();
    end

    function onRadiusEdit(src, ~)
        val = str2double(get(src, 'String'));
        if isnan(val)
            set(src, 'String', sprintf('%.3f', radius));
            return;
        end
        val = max(get(radius_slider, 'Min'), min(get(radius_slider, 'Max'), val));
        radius = val;
        set(radius_slider, 'Value', radius);
        set(src, 'String', sprintf('%.3f', radius));
        update_spheres();
    end

    function onPickColor(~, ~)
        c = uisetcolor(color, 'Pick sphere color');
        if isequal(size(c), [1 3])
            color = c;
            set(h_spheres,'FaceColor',color);
        end
    end

end

function h = add_spheres(ax, centers, radius, color)
% centers: [N x 3] (mm, same space as atlas mesh)
% radius : display radius (mm)

if isempty(centers)
    h = gobjects(0, 1);
    return;
end

% base unit sphere -> triangles
[X, Y, Z] = sphere(32);
[F0, V0] = surf2patch(X * radius, Y * radius, Z * radius, 'triangles');
nv = size(V0, 1);
nf = size(F0, 1);

k = size(centers, 1);
V = zeros(nv * k, 3);
F = zeros(nf * k, 3);

for i = 1:k
    vi = (i - 1) * nv + (1:nv);
    fi = (i - 1) * nf + (1:nf);
    V(vi, :) = V0 + centers(i, :);
    F(fi, :) = F0 + (i - 1) * nv;
end

h = patch(ax, 'Faces', F, 'Vertices', V, ...
          'FaceColor', color, 'EdgeColor', 'none');
h.UserData = struct('centers', repelem(centers,nv,1), 'unit', repmat(V0/radius,k,1));
lighting(ax, 'gouraud'); material(ax,'dull'); camlight(ax, 'headlight');
end
