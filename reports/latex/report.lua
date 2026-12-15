local stringify = pandoc.utils.stringify

local function latex(text)
  return pandoc.RawBlock("latex", text)
end

local function tail(items, start)
  local result = pandoc.List()
  for index = start, #items do
    result:insert(items[index])
  end
  while result[1] and result[1].tag == "Space" do
    result:remove(1)
  end
  return result
end

local function numbered_caption(block, kind)
  if not block or block.tag ~= "Para" then
    return nil
  end
  local marker = block.content[1]
  if not marker or (marker.tag ~= "Emph" and marker.tag ~= "Strong") then
    return nil
  end
  local number, title = stringify(marker.content):match("^" .. kind .. " ([%w.]+)%. (.+)$")
  if not number then
    return nil
  end
  return number, title, tail(block.content, 2)
end

local function caption(title, note)
  local heading = pandoc.read(title, "gfm").blocks[1].content
  local text = pandoc.List({pandoc.Plain(heading)})
  if note and #note > 0 then
    text:insert(pandoc.Para(note))
  end
  return pandoc.Caption(text, heading)
end

local function repository_path(path)
  path = path:gsub("\\", "/")
  if path:sub(1, 3) == "../" then
    return pandoc.path.normalize(path:sub(4)):gsub("\\", "/")
  end
  return "reports/" .. path
end

local function table_widths(tbl, section)
  local fixed = {
    ["A.5"] = {.22, .22, .10, .08, .08, .11, .10, .09},
    ["B.3"] = {.20, .16, .16, .16, .16, .16},
  }
  if fixed[section] and #fixed[section] == #tbl.colspecs then
    local specs = tbl.colspecs
    for index, width in ipairs(fixed[section]) do
      specs[index] = {specs[index][1], width}
    end
    tbl.colspecs = specs
    return
  end

  local lengths = {}
  for index = 1, #tbl.colspecs do
    lengths[index] = 4
  end

  local function measure(rows)
    for _, row in ipairs(rows) do
      for index, cell in ipairs(row.cells) do
        local length = utf8.len(stringify(cell.contents))
        lengths[index] = math.max(lengths[index], length)
      end
    end
  end

  measure(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do
    measure(body.head)
    measure(body.body)
  end

  local weight_sum = 0
  for index, length in ipairs(lengths) do
    lengths[index] = math.sqrt(length)
    weight_sum = weight_sum + lengths[index]
  end

  local specs = tbl.colspecs
  for index, spec in ipairs(specs) do
    specs[index] = {spec[1], lengths[index] / weight_sum}
  end
  tbl.colspecs = specs
end

local names = {
  ["A.5"] = "Répartition des réglages retenus entre les bornes des grilles",
  ["B.1"] = "Mesures du pilote de parallélisme",
  ["B.2"] = "Temps et ressources par modèle sur le pilote d’origine",
  ["B.3"] = "Estimation de la durée du benchmark sur le jeu complet",
  ["C.2"] = "Métriques du CNN 2D sur les prédictions hors pli",
  ["C.3"] = "Métriques par classe sur le test commun",
  ["D"] = "Quartiles des descripteurs avant et après augmentation",
  ["E"] = "Correspondance entre les notebooks, le rapport et les résultats",
}

local function normalise(document)
  local blocks, source = pandoc.List(), document.blocks
  local figures, tables = {}, {}
  local appendix, subsection, subsection_title, detail
  local landscape, in_appendices, skip_contents = false, false, false
  local table_number = 0

  local function layout(change)
    if change ~= landscape then
      blocks:insert(latex(change and "\\begin{landscape}" or "\\end{landscape}"))
      landscape = change
    end
  end

  local index = 1
  while index <= #source do
    local block = source[index]
    if block.tag == "Header" then
      local title = stringify(block.content)
      if block.level == 1 then
        document.meta.title = pandoc.MetaInlines(block.content)
      elseif title == "Sommaire" then
        skip_contents = true
        blocks:insert(latex("\\clearpage\n\\tableofcontents\n\\clearpage"))
      elseif title == "Résumé" or title == "Remerciements" then
        blocks:insert(latex("\\section*{" .. title .. "}"))
      else
        skip_contents = false
        if title == "7. Difficultés rencontrées" or title == "9. Bibliographie" then
          blocks:insert(latex("\\clearpage"))
        end
        local annex_id = title:match("^Annexe ([A-Z])%. ")
        if annex_id then
          layout(false)
          if annex_id ~= "E" then
            blocks:insert(latex("\\clearpage"))
          end
          if not in_appendices then
            blocks:insert(latex("\\appendix\n\\ReportAppendices"))
            in_appendices = true
          end
          if annex_id == "A" then
            layout(true)
          end
          appendix, subsection, detail = annex_id, annex_id, nil
          table_number = 0
          block.content = tail(block.content, 5)
        else
          local part = title:match("^([A-Z]%.%d+) ")
          if part then
            subsection, detail = part, nil
            local wide = subsection:match("^A%.[1-6]$")
            layout(not not wide)
            block.content = tail(block.content, 2)
            subsection_title = stringify(block.content)
          elseif block.level == 4 then
            detail = title
          elseif title:match("^%d+%.?%d*%.? ") then
            block.content = tail(block.content, 2)
          end
        end
        block.level = block.level - 1
        blocks:insert(block)
      end
    elseif not skip_contents then
      local item = block.content and block.content[1]
      if index == 2 and stringify(block):match("^Projet de fin de formation") then
        -- Le sous-titre est composé sur la page de garde.
      elseif block.tag == "Para" and #block.content == 1 and item.tag == "Image" then
        local number, title, note = numbered_caption(source[index + 1], "Figure")
        if number then
          figures[number] = true
          item.src = repository_path(item.src)
          local multi_panel = number == "6" or number == "18" or number == "19" or number:match("^A%.")
          item.attributes.width = number == "C.2" and "78%" or (number == "C.3" and "54%" or "100%")
          item.attributes.height = multi_panel and "64%" or "54%"
          blocks:insert(pandoc.Figure({pandoc.Plain({item})}, caption(title, note), pandoc.Attr("fig:" .. number)))
          index = index + 1
        else
          item.src = repository_path(item.src)
          blocks:insert(block)
        end
      elseif block.tag == "Table" then
        local number, title, note = numbered_caption(source[index + 1], "Tableau")
        table_number = table_number + 1
        if not number and appendix then
          number = appendix .. "." .. table_number
          local prefix = subsection == "A.6" and "Métriques par classe" or "Validation externe"
          title = detail and prefix .. " · " .. detail or names[subsection] or subsection_title
        end
        if number then
          tables[number] = true
          block.identifier = "tab:" .. number
          block.caption = caption(title)
        end
        table_widths(block, subsection)
        local rows = 0
        for _, body in ipairs(block.bodies) do
          rows = rows + #body.body
        end
        local previous = blocks[#blocks]
        if previous and previous.tag == "Header" then
          blocks:remove(#blocks)
        else
          previous = nil
        end
        local lines_needed = math.min(15, rows + (previous and 5 or 3))
        if number == "12" or number == "15" or number == "17" then
          -- Reserve space for the wrapped cells in the selection and interpretation tables.
          lines_needed = 15
        end
        blocks:insert(latex("\\Needspace{" .. lines_needed .. "\\baselineskip}"))
        if previous then
          blocks:insert(previous)
        end
        blocks:insert(block)
        if note then
          if #note > 0 then
            blocks:insert(pandoc.Para(note))
          end
          index = index + 1
        end
        if landscape and subsection == "A.4" then
          layout(false)
        end
      else
        blocks:insert(block)
      end
    end
    index = index + 1
  end
  layout(false)
  document.blocks = blocks
  return document, figures, tables
end

local function reference_number(inline)
  if inline and inline.tag == "Str" then
    local number, ending = inline.text:match("^([A-Z]%.%d+)([%p]*)$")
    if number then
      return number, ending
    end
    return inline.text:match("^(%d+)([%p]*)$")
  end
end

local function rewrite_references(figures, tables)
  return function(inlines)
    local output = pandoc.List()
    local index = 1
    while index <= #inlines do
      local word = inlines[index]
      local term = word.tag == "Str" and word.text:lower() or ""
      local kind, labels
      if term == "figure" or term == "figures" then
        kind, labels = "fig", figures
      elseif term == "tableau" or term == "tableaux" then
        kind, labels = "tab", tables
      end
      output:insert(word)
      local gap = inlines[index + 1]
      local number, ending = reference_number(inlines[index + 2])
      if kind and gap and gap.tag == "Space" and number and labels[number] then
        output:insert(pandoc.RawInline("latex", "~\\ref{" .. kind .. ":" .. number .. "}" .. ending))
        index = index + 2
        local separator = inlines[index + 2]
        local last, punctuation = reference_number(inlines[index + 4])
        if separator and separator.tag == "Str" and separator.text == "à" and last and labels[last] then
          output:extend({pandoc.Space(), separator, pandoc.RawInline("latex", "~\\ref{" .. kind .. ":" .. last .. "}" .. punctuation)})
          index = index + 4
        end
      end
      index = index + 1
    end
    return output
  end
end

function Pandoc(document)
  local figures, tables
  document, figures, tables = normalise(document)
  local cohort = pandoc.Plain({pandoc.Str(stringify(document.meta.cohort or ""))})
  local value = pandoc.write(pandoc.Pandoc({cohort}), "latex"):gsub("%s+$", "")
  document.blocks:insert(1, latex("\\ReportCover{" .. value .. "}"))
  local repo = stringify(document.meta["report-repo"] or "")
  local revision = stringify(document.meta["report-revision"] or "")
  return document:walk({
    Inlines = rewrite_references(figures, tables),
    Link = function(link)
      local target = link.target
      if not target:match("^%a[%w+.-]*:") and target:sub(1, 1) ~= "#" then
        local path, fragment = target:match("^([^#]*)(.*)$")
        if repo ~= "" and revision ~= "" then
          local route = path:sub(-1) == "/" and "/tree/" or "/blob/"
          link.target = repo .. route .. revision .. "/" .. repository_path(path) .. fragment
        elseif path:sub(-1) == "/" then
          -- Hyperref interprète un dossier relatif comme une destination PDF.
          return link.content
        else
          -- Le PDF et son fichier TeX se trouvent tous deux deux niveaux sous la racine.
          link.target = "../../" .. repository_path(path) .. fragment
        end
      end
      return link
    end,
  })
end
